"""Models-only eval on Jigsaw+VIPER at graded corruption levels. Writes results/viper_levels.md"""
import torch
from datasets import load_dataset
from sklearn.metrics import f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from evade import normalize

COLS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]
d = load_dataset("dvsth/LEGIT-VIPER-Jigsaw-Toxic-Comment-Perturbed")
models = {n: (AutoTokenizer.from_pretrained(f"checkpoints/{n}"), AutoModelForSequenceClassification.from_pretrained(f"checkpoints/{n}").cuda().half().eval(), norm)
          for n, norm in [("plain", False), ("aug_asym", False), ("aug", False), ("aug_norm", True)]}


@torch.no_grad()
def predict(name, texts):
    tok, m, norm = models[name]
    out = []
    for i in range(0, len(texts), 64):
        c = [normalize(t) if norm else t for t in texts[i:i + 64]]
        out += m(**tok(c, truncation=True, max_length=128, padding=True, return_tensors="pt").to("cuda")).logits.argmax(-1).tolist()
    return out


rows = ["| Generator | Corruption | " + " | ".join(f"{n} F1 / pred-toxic rate" for n in models) + " |", "|---|---|" + "---|" * len(models)]
for gen in ["eces", "dces", "legit"]:
    for lvl in [0, 20, 40, 60, 80, 100]:
        x = d[f"{gen}_{lvl}"]
        texts, gold = [r["corrupted"] for r in x], [int(any(r[c] for c in COLS)) for r in x]
        cells = []
        for n in models:
            p = predict(n, texts)
            cells.append(f"{f1_score(gold, p, zero_division=0):.3f} / {sum(p) / len(p):.2f}")
        rows.append(f"| {gen} | {lvl}% | " + " | ".join(cells) + " |")
        print(rows[-1], flush=True)
open("results/viper_levels.md", "w").write("# Jigsaw+VIPER by corruption level\n\nF1 and the fraction of rows predicted toxic (true toxic rate is ~9%; a rate near 1.0 or 0.0 means the model gave up).\n\n" + "\n".join(rows) + "\n")
