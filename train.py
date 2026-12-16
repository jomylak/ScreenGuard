"""Fine-tune distilroberta-base. Usage: python train.py --name aug [--augment] [--normalize]"""
import argparse
import json
import os
import random

import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from evade import evade, normalize, weird_spacing

MODEL = "distilroberta-base"
ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--augment", action="store_true", help="perturb ~30%% of toxic AND benign train rows + weird-spacing benign negatives")
ap.add_argument("--normalize", action="store_true", help="NFKC + strip zero-width before tokenizing")
ap.add_argument("--batch", type=int, default=32)  # drop to 16 if VRAM runs out
ap.add_argument("--epochs", type=int, default=2)
ap.add_argument("--lr", type=float, default=2e-5)
ap.add_argument("--seed", type=int, default=42)
args = ap.parse_args()

random.seed(args.seed)
torch.manual_seed(args.seed)
rng = random.Random(args.seed)
load = lambda n: [json.loads(l) for l in open(f"data/{n}.jsonl")]
train, val = load("train"), load("val")

if args.augment:
    benign = [r for r in train if r["label"] == 0 and r["src"] == "civil"]
    for r in train:
        # perturb BOTH classes at the same rate: perturbing only toxic rows teaches "weird characters = toxic"
        if r["src"] == "civil" and rng.random() < 0.3:
            r["text"] = evade(r["text"], rng)
    train += [{"text": weird_spacing(r["text"], rng), "label": 0} for r in rng.sample(benign, 1500)]
    rng.shuffle(train)

prep = normalize if args.normalize else (lambda t: t)
tok = AutoTokenizer.from_pretrained(MODEL)


def collate(rows):
    enc = tok([prep(r["text"]) for r in rows], truncation=True, max_length=128, padding=True, return_tensors="pt")
    enc["labels"] = torch.tensor([r["label"] for r in rows])
    return enc


dl = DataLoader(train, batch_size=args.batch, shuffle=True, collate_fn=collate, num_workers=4)
vdl = DataLoader(val, batch_size=64, collate_fn=collate, num_workers=2)
dev = "cuda"
model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=2).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
steps = len(dl) * args.epochs
sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
scaler = torch.amp.GradScaler()  # fp16 autocast + loss scaling

for ep in range(args.epochs):
    model.train()
    for i, b in enumerate(dl):
        b = {k: v.to(dev) for k, v in b.items()}
        with torch.autocast("cuda", dtype=torch.float16):
            loss = model(**b).loss
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        if i % 100 == 0:
            print(f"ep{ep} step {i}/{len(dl)} loss {loss.item():.4f}", flush=True)
    model.eval()
    preds, gold = [], []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for b in vdl:
            b = {k: v.to(dev) for k, v in b.items()}
            y = b.pop("labels")
            preds += model(**b).logits.argmax(-1).tolist()
            gold += y.tolist()
    print(f"== epoch {ep} val F1 {f1_score(gold, preds):.4f}", flush=True)
    out = f"checkpoints/{args.name}"
    os.makedirs(out, exist_ok=True)
    model.save_pretrained(out)  # checkpoint every epoch
    tok.save_pretrained(out)
    json.dump({"normalize": args.normalize, "augment": args.augment}, open(f"{out}/run.json", "w"))
print("done", args.name)
