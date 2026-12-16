"""v3 evaluation: word list, Detoxify (unitary/toxic-bert), v2, v3 models; bootstrap CIs; latency. Writes results/results_v3.md/.json.
Test sets are generated exactly as in eval.py (same seed/order). No threshold or setting is chosen here (v3 threshold comes from val, in run.json)."""
import json
import multiprocessing
import os
import random
import time

import numpy as np
import torch
from better_profanity import profanity
from datasets import load_dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from evade import evade, normalize, normalize_v1

SEED = 42
load = lambda n: [json.loads(l) for l in open(f"data/{n}.jsonl")]
test, hn = load("test"), load("hardneg_test")
rng = random.Random(SEED)
evaded = [{**r, "text": evade(r["text"], rng) if r["label"] == 1 else r["text"]} for r in test]
evaded_sym = [{**r, "text": evade(r["text"], rng)} for r in test]
sets = {"clean": test, "evaded": evaded, "evaded_sym": evaded_sym, "hardneg": hn}
g = json.load(open("gaming_test.json"))
sets["gaming"] = [{"text": t, "label": 0} for t in g["benign"]] + [{"text": t, "label": 1} for t in g["toxic"]]
sets["OLID"] = [{"text": r["text"], "label": r["label"]} for r in load_dataset("cardiffnlp/tweet_eval", "offensive", split="test")]
sets["ToxiGen"] = [{"text": r["text"], "label": int(r["toxicity_human"] >= 3)} for r in load_dataset("toxigen/toxigen-data", "annotated", split="test")]
viper = load_dataset("dvsth/LEGIT-VIPER-Jigsaw-Toxic-Comment-Perturbed")
C = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]
for k, n in [("eces_100", "VIPER-eces"), ("dces_100", "VIPER-dces"), ("legit_100", "LEGIT")]:
    sets[n] = [{"text": r["corrupted"], "label": int(any(r[c] for c in C))} for r in viper[k]]
CI_SETS = ["clean", "evaded_sym", "gaming"]
dev = "cuda"


def make_model(path, norm, hf=False, device=dev):
    tok = AutoTokenizer.from_pretrained(path)
    m = AutoModelForSequenceClassification.from_pretrained(path).to(device).eval()
    if device == "cuda":
        m.half()

    @torch.no_grad()
    def probs(texts, bs=64):
        out = []
        for i in range(0, len(texts), bs):
            chunk = [norm(t) if norm else t for t in texts[i:i + bs]]
            lg = m(**tok(chunk, truncation=True, max_length=128, padding=True, return_tensors="pt").to(device)).logits.float()
            out += (lg[:, 0].sigmoid() if hf else lg.softmax(-1)[:, 1]).tolist()  # hf=Detoxify: label 0 = "toxic", multi-label sigmoid
        return np.array(out)

    return probs


def wordlist_probs(texts, cache="logs/wordlist_cache.json"):
    c = json.load(open(cache)) if os.path.exists(cache) else {}
    miss = [t for t in set(texts) if t not in c]
    if miss:
        profanity.load_censor_words()
        with multiprocessing.Pool(6) as pool:  # per-call cost is ~50 ms, so parallelise
            c.update(zip(miss, pool.map(profanity.contains_profanity, miss, chunksize=64)))
        c = {t: int(v) for t, v in c.items()}
        json.dump(c, open(cache, "w"))
    return np.array([c[t] for t in texts], dtype=float)


def f1_of(y, p):
    tp = (y & p).sum(-1); fp = (~y & p).sum(-1); fn = (y & ~p).sum(-1)
    return 2 * tp / np.maximum(2 * tp + fp + fn, 1)


def metrics(y, p, boot):
    y, p = y.astype(bool), p.astype(bool)
    tp, fp, fn = (y & p).sum(), (~y & p).sum(), (y & ~p).sum()
    d = {"p": tp / max(tp + fp, 1), "r": tp / max(tp + fn, 1), "f1": float(f1_of(y, p)), "fpr": float(p[~y].mean())}
    if boot is not None:
        idx = boot  # (1000, n) shared resample indices -> paired across models
        s = f1_of(y[idx], p[idx])
        d["ci"] = [float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))]
    return d


brng = np.random.default_rng(SEED)
boots = {k: brng.integers(0, len(sets[k]), (1000, len(sets[k]))) for k in CI_SETS}
gold = {k: np.array([r["label"] for r in v]) for k, v in sets.items()}

# (label, loader, threshold or None=0.5)
V3 = "checkpoints/v3_aug_norm"
thr = json.load(open(f"{V3}/run.json"))["threshold_val_fpr5"]
configs = [
    ("Word list (better-profanity)", lambda: wordlist_probs, 0.5),
    ("Detoxify (unitary/toxic-bert, thr 0.5)", lambda: make_model("unitary/toxic-bert", None, hf=True), 0.5),
    ("v2 plain", lambda: make_model("checkpoints/plain", None), 0.5),
    ("v2 aug_norm (+ normalize_v1)", lambda: make_model("checkpoints/aug_norm", normalize_v1), 0.5),
    ("v2 aug_norm (+ new normalize)", lambda: make_model("checkpoints/aug_norm", normalize), 0.5),
    ("v3_plain", lambda: make_model("checkpoints/v3_plain", None), 0.5),
    ("v3_plain (+ new normalize)", lambda: make_model("checkpoints/v3_plain", normalize), 0.5),
    ("v3_aug_norm, argmax (thr 0.5)", lambda: make_model(V3, normalize), 0.5),
    (f"v3_aug_norm, val-tuned thr {thr:.3f} (5% val FPR)", lambda: make_model(V3, normalize), thr),
]
results, fns = {}, {}
for label, mk, th in configs:
    k = "v3an" if "v3_aug_norm," in label else label
    if k not in fns:
        fns[k] = mk()
    results[label] = {}
    for s, rows in sets.items():
        p = fns[k]([r["text"] for r in rows]) > th
        results[label][s] = metrics(gold[s], p, boots.get(s)) if s != "hardneg" else {"fpr": float(p.mean())}
    print(label, {s: round(v.get("f1", v["fpr"]), 3) for s, v in results[label].items()}, flush=True)
fns.clear()
torch.cuda.empty_cache()

# seeds (argmax, clean + sym-evaded only)
seeds = {}
for name in ["v3_aug_norm", "v3_aug_norm_s43", "v3_aug_norm_s44"]:
    if os.path.exists(f"checkpoints/{name}/run.json"):
        fn = make_model(f"checkpoints/{name}", normalize)
        seeds[name] = {s: metrics(gold[s], fn([r["text"] for r in sets[s]]) > 0.5, None)["f1"] for s in ["clean", "evaded_sym"]}
        print(name, seeds[name], flush=True)


def latency(fn, texts, bs, n, device):
    b = [texts[i * bs:(i + 1) * bs] for i in range(n + 3)]
    for x in b[:3]:
        fn(x, bs)
    if device == "cuda":
        torch.cuda.synchronize()
    t = time.perf_counter()
    for x in b[3:]:
        fn(x, bs)
    if device == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t) / n / bs * 1000


lat, texts = {}, [r["text"] for r in test]  # distinct messages
for d in ["cuda", "cpu"]:
    fn = make_model(V3, normalize, device=d)
    for bs in [1, 32]:
        lat[f"{d} bs={bs}"] = latency(fn, texts, bs, 50 if d == "cuda" else 15, d)
        print(d, bs, lat[f"{d} bs={bs}"], flush=True)
json.dump({"results": results, "seeds": seeds, "latency": lat, "v3_threshold": thr}, open("results/results_v3.json", "w"), indent=1, default=float)

f = lambda x: f"{x:.3f}"
ci = lambda d: f"{f(d['f1'])} [{f(d['ci'][0])}, {f(d['ci'][1])}]"
md = ["# Results v3", "",
      f"Same test sets as results/results.md (clean {len(test)} rows balanced; evaded = toxic rows perturbed; sym-evaded = all rows perturbed; hardneg {len(hn)} gaming phrases; gaming = 140 hand-written lines). "
      "F1 with bootstrap 95% CI (1000 resamples, seed 42, paired across models). Detoxify = unitary/toxic-bert, `toxic` sigmoid > 0.5, max_len 128. "
      "v3 = trained on data/train_v3.jsonl (60k toxic + 60k benign Civil Comments + gaming rows); aug: 30% perturbed both classes, 10% OCR noise, 30% `Name: ` prefix.", "",
      "## Main table", "", "| Model | Clean F1 [95% CI] | Sym-evaded F1 [95% CI] | Gaming F1 [95% CI] | Gaming FPR | Hard-neg FPR | Clean FPR |", "|---|---|---|---|---|---|---|"]
for l, r in results.items():
    md.append(f"| {l} | {ci(r['clean'])} | {ci(r['evaded_sym'])} | {ci(r['gaming'])} | {f(r['gaming']['fpr'])} | {f(r['hardneg']['fpr'])} | {f(r['clean']['fpr'])} |")
md += ["", "## Clean / evaded detail", "", "| Model | Clean P | Clean R | Evaded F1 | Sym-evaded P | Sym-evaded R | Sym-evaded FPR |", "|---|---|---|---|---|---|---|"]
for l, r in results.items():
    md.append(f"| {l} | {f(r['clean']['p'])} | {f(r['clean']['r'])} | {f(r['evaded']['f1'])} | {f(r['evaded_sym']['p'])} | {f(r['evaded_sym']['r'])} | {f(r['evaded_sym']['fpr'])} |")
ind = ["OLID", "ToxiGen", "VIPER-eces", "VIPER-dces", "LEGIT"]
md += ["", "## Independent sets (F1 / FPR)", "", "| Model | " + " | ".join(ind) + " |", "|---|" + "---|" * len(ind)]
for l, r in results.items():
    md.append(f"| {l} | " + " | ".join(f"{f(r[k]['f1'])} / {f(r[k]['fpr'])}" for k in ind) + " |")
if seeds:
    a = lambda k: np.array([v[k] for v in seeds.values()])
    md += ["", "## Seeds (v3_aug_norm, argmax)", "", "| Run | Clean F1 | Sym-evaded F1 |", "|---|---|---|"]
    md += [f"| {n} | {f(v['clean'])} | {f(v['evaded_sym'])} |" for n, v in seeds.items()]
    md.append(f"| mean +- std (n={len(seeds)}) | {a('clean').mean():.3f} +- {a('clean').std(ddof=1) if len(seeds) > 1 else 0:.3f} | {a('evaded_sym').mean():.3f} +- {a('evaded_sym').std(ddof=1) if len(seeds) > 1 else 0:.3f} |")
md += ["", "## Latency (v3_aug_norm, ms per message, distinct messages; fp16 GPU / fp32 CPU, includes normalize + tokenize)", "", "| Setting | ms/message |", "|---|---|"]
md += [f"| {k} | {v:.2f} |" for k, v in lat.items()]
open("results/results_v3.md", "w").write("\n".join(md) + "\n")
print("wrote results/results_v3.md")
