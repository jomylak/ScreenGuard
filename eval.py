"""Evaluate word list + models; write results/results.md. Usage: python eval.py"""
import json
import random
import time

import torch
from better_profanity import profanity
from sklearn.metrics import precision_recall_fscore_support
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from evade import evade, normalize

SEED = 42
load = lambda n: [json.loads(l) for l in open(f"data/{n}.jsonl")]
test, hn = load("test"), load("hardneg_test")
rng = random.Random(SEED)
evaded = [{**r, "text": evade(r["text"], rng) if r["label"] == 1 else r["text"]} for r in test]
evaded_sym = [{**r, "text": evade(r["text"], rng)} for r in test]  # both classes perturbed: no "weird text = toxic" shortcut
sets = {"clean": test, "evaded": evaded, "evaded_sym": evaded_sym, "hardneg": hn}

# --- independent sets (never trained on, different generators/domains) ---
from datasets import load_dataset
g = json.load(open("gaming_test.json"))
gaming = [{"text": t, "label": 0} for t in g["benign"]] + [{"text": t, "label": 1} for t in g["toxic"]]
olid = [{"text": r["text"], "label": r["label"]} for r in load_dataset("cardiffnlp/tweet_eval", "offensive", split="test")]
tg = [{"text": r["text"], "label": int(r["toxicity_human"] >= 3)} for r in load_dataset("toxigen/toxigen-data", "annotated", split="test")]
viper = load_dataset("dvsth/LEGIT-VIPER-Jigsaw-Toxic-Comment-Perturbed")  # third-party perturbation generators
vp = lambda k: [{"text": r["corrupted"], "label": int(any(r[c] for c in ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]))} for r in viper[k]]
ext = {"gaming (hand-written)": gaming, "OLID tweets": olid, "ToxiGen": tg,
       "Jigsaw+VIPER (eces)": vp("eces_100"), "Jigsaw+VIPER (dces)": vp("dces_100"), "Jigsaw+LEGIT": vp("legit_100")}
sets.update(ext)

profanity.load_censor_words()
wordlist = lambda texts: [int(profanity.contains_profanity(t)) for t in texts]


def make_model(name, norm, dev="cuda"):
    tok = AutoTokenizer.from_pretrained(f"checkpoints/{name}")
    m = AutoModelForSequenceClassification.from_pretrained(f"checkpoints/{name}").to(dev).eval()
    if dev == "cuda":
        m.half()

    @torch.no_grad()
    def predict(texts, bs=64):
        out = []
        for i in range(0, len(texts), bs):
            chunk = [normalize(t) if norm else t for t in texts[i:i + bs]]
            enc = tok(chunk, truncation=True, max_length=128, padding=True, return_tensors="pt").to(dev)
            out += m(**enc).logits.argmax(-1).tolist()
        return out

    return predict


def score(pred_fn, name):
    row = {}
    for sname, rows in sets.items():
        texts, gold = [r["text"] for r in rows], [r["label"] for r in rows]
        p = pred_fn(texts)
        if sname == "hardneg":  # all gold = 0: report false positive rate
            row[sname] = {"fpr": sum(p) / len(p)}
        else:
            pr, rc, f1, _ = precision_recall_fscore_support(gold, p, average="binary", zero_division=0)
            neg = [x for x, y in zip(p, gold) if y == 0]
            row[sname] = {"p": pr, "r": rc, "f1": f1, "fpr": sum(neg) / len(neg)}
    return row


def latency(pred_fn, dev, texts, bs, n_batches=20):
    batches = [texts[i * bs:(i + 1) * bs] for i in range(n_batches + 3)]
    for b in batches[:3]:
        pred_fn(b, bs)
    if dev == "cuda":
        torch.cuda.synchronize()
    t = time.perf_counter()
    for b in batches[3:]:
        pred_fn(b, bs)
    if dev == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t) / n_batches / bs * 1000  # ms per message


configs = [("Word list (better-profanity)", None, False), ("Plain model", "plain", False),
           ("Plain model + normalize", "plain", True), ("Augmented model, toxic-only perturbation (v1)", "aug_asym", False), ("Augmented model", "aug", False),
           ("Augmented model + normalize", "aug", True), ("Augmented (trained w/ normalize) + normalize", "aug_norm", True),
           ("Aug (v1, toxic-only) trained w/ normalize + normalize", "aug_norm_asym", True)]
results = {}
for label, ckpt, norm in configs:
    results[label] = score(wordlist if ckpt is None else make_model(ckpt, norm), label)
    print(label, results[label], flush=True)

lat = {}
texts = [r["text"] for r in test]
for dev in ["cuda", "cpu"]:
    fn = make_model("aug_norm", True, dev)
    for bs in [1, 32]:
        lat[f"{dev} bs={bs}"] = latency(fn, dev, texts, bs, 50 if dev == "cuda" else 10)
        print(dev, bs, lat[f"{dev} bs={bs}"], flush=True)
lat["wordlist bs=1 cpu"] = latency(lambda t, bs: wordlist(t), "cpu", texts, 1, 200)

f = lambda x: f"{x:.3f}"
md = ["# Results", "", f"Test set: {len(test)} Civil Comments rows (balanced). Evaded set: same rows, 1-2 random perturbations on every toxic row. "
      f"Sym-evaded set: 1-2 perturbations on EVERY row (both classes), so perturbation is not a label cue. Hard-negative set: {len(hn)} gaming phrases (templates never seen in training), all non-toxic.", "",
      "| Model | Clean P | Clean R | Clean F1 | Evaded P | Evaded R | Evaded F1 | Sym-evaded F1 | Sym-evaded FPR | Hard-neg FPR |", "|---|---|---|---|---|---|---|---|---|---|"]
for label, r in results.items():
    md.append(f"| {label} | {f(r['clean']['p'])} | {f(r['clean']['r'])} | {f(r['clean']['f1'])} | {f(r['evaded']['p'])} | "
              f"{f(r['evaded']['r'])} | {f(r['evaded']['f1'])} | {f(r['evaded_sym']['f1'])} | {f(r['evaded_sym']['fpr'])} | {f(r['hardneg']['fpr'])} |")
md += ["", "## Independent sets (no retraining; F1, plus false-positive rate on non-toxic rows)", "",
       "Gaming = 140 hand-written lines (100 benign, 40 toxic). OLID = tweets. ToxiGen = implicit hate (toxicity_human >= 3). "
       "Jigsaw+VIPER/LEGIT = Jigsaw comments perturbed by third-party generators (100% corrupted).", "",
       "| Model | " + " | ".join(f"{k} F1 / FPR" for k in ext) + " |", "|---|" + "---|" * len(ext)]
for label, r in results.items():
    md.append(f"| {label} | " + " | ".join(f"{f(r[k]['f1'])} / {f(r[k]['fpr'])}" for k in ext) + " |")
md += ["", "## Latency (ms per message, `aug_norm` model, fp16 on GPU / fp32 on CPU)", "", "| Setting | ms/message |", "|---|---|"]
md += [f"| {k} | {v:.2f} |" for k, v in lat.items()]
open("results/results.md", "w").write("\n".join(md) + "\n")
json.dump({"results": results, "latency": lat}, open("results/results.json", "w"), indent=1)
print("wrote results/results.md")
