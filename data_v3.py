"""Build data/train_v3.jsonl: ~60k toxic + ~60k benign Civil Comments rows (all 1.8M scanned), none sharing text with val/test.
val/test/hardneg_test are NOT touched. Gaming hard negatives / toxic-gaming rows are copied from the old train.jsonl. Run: python data_v3.py"""
import json
import random

from datasets import load_dataset

N = 60_000
load = lambda n: [json.loads(l) for l in open(f"data/{n}.jsonl")]
held = {r["text"] for n in ["val", "test"] for r in load(n)}
old = load("train")
ds = load_dataset("google/civil_comments", split="train")
texts, tox = ds["text"], ds["toxicity"]
pos, neg, seen = [], [], set()
for t, y in zip(texts, tox):
    t = t.strip()
    if not t or len(t) > 600 or t in held or t in seen:
        continue
    seen.add(t)
    (pos if y >= 0.5 else neg).append(t)
print("pool toxic/benign:", len(pos), len(neg))
rng = random.Random(42)
rows = [{"text": t, "label": 1, "src": "civil"} for t in rng.sample(pos, N)] + [{"text": t, "label": 0, "src": "civil"} for t in rng.sample(neg, N)]
rows += [r for r in old if r["src"] != "civil"]
rng.shuffle(rows)
assert not any(r["text"] in held for r in rows)
with open("data/train_v3.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("train_v3", len(rows), "toxic", sum(r["label"] for r in rows))
