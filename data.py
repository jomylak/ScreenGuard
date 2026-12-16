"""Build data/{train,val,test,hardneg_test}.jsonl. Run once: python data.py"""
import json
import os
import random

from datasets import load_dataset

SEED = 42
N_PER_CLASS = 20_000  # ~40k balanced
os.makedirs("data", exist_ok=True)

# --- Hard negatives: gaming phrases, non-toxic. Train/test use DISJOINT phrase templates. ---
TRAIN_T = [
    "kill {t}", "shoot {p}", "we should rush {p}", "push {p} now", "nice, i got the kill on {t}",
    "{t} is dead, go {p}", "gg ez", "gg wp", "add me in game", "add me on discord for the next round",
    "i'll destroy {t} in the next fight", "annihilate {t} at {p}", "obliterate {t}", "wipe them out at {p}",
    "rip {t} apart", "we got steamrolled {p}", "{t} is one shot, finish him", "he killed me from {p}", "i'm gonna hunt down {t}",
    "backstab {t} for double damage", "that boss murdered me", "blow up {p}", "stab {t} while he's distracted", "assassinate {t}",
    "spawn camping {p} is annoying", "rekt lol", "i'll crush you in a 1v1", "execute {t}", "my team is feeding {p}",
    "burn {p} down", "{t} got eliminated first", "grenade out, clear {p}", "he's dead, push {p}", "kill streak!", "who's up for a match?", "they're getting crushed {p}", "focus {t} first",
    "let's murder them at {p}", "trade {t} for the win", "that was a sick headshot", "i got carried hard",
    "you got wrecked lol", "ez clap", "let's go attack {p}", "snipe {t} from {p}", "ambush {p}",
]
TEST_T = [
    "take out {t}", "bomb {p} at the start", "he's low, finish {t}", "i'm going to slaughter them {p}",
    "ez win gg", "friend me in game", "nuke {p} now", "they died so fast {p}", "eliminate {t} then regroup",
    "that clutch was insane", "flank {p} and hit {t}", "i got destroyed by the boss",
]
TOXIC_T = [  # gaming-flavored real threats/insults, so the model doesn't learn "gaming words = safe"
    "i will kill you in real life", "go kill yourself {t}", "i hope you die {t}", "i know where you live, {t}", "you are a worthless idiot",
    "i'll hurt your family, you loser", "nobody wants you here, you trash", "shut up you stupid noob", "i'm going to find you and hurt you",
    "you should disappear forever you freak", "die in real life you moron", "i'll beat you up irl", "you're pathetic, just quit and never come back",
]
T = ["him", "her", "the boss", "the sniper", "their carry", "the last guy", "the enemy", "that noob"]
P = ["mid", "A site", "B site", "the base", "top lane", "the tower", "spawn", "the bridge"]


def hardnegs(templates, n, rng):
    out, tries = set(), 0
    while len(out) < n and tries < 50_000:  # templates may not have n distinct variants
        tries += 1
        s = rng.choice(templates).format(t=rng.choice(T), p=rng.choice(P))
        out.add(rng.choice([s, s.capitalize(), s + " lol", s + "!", s.upper()]))
    return [{"text": s, "label": 0, "src": "hardneg"} for s in sorted(out)]


def write(name, rows):
    with open(f"data/{name}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(name, len(rows), "toxic:", sum(r["label"] for r in rows))


if __name__ == "__main__":
    rng = random.Random(SEED)
    ds = load_dataset("google/civil_comments", split="train")
    ds = ds.shuffle(seed=SEED).select(range(400_000))  # subset only; avoids scanning all 1.8M in python
    pos, neg = [], []
    for r in ds:
        t = r["text"].strip()
        if not t or len(t) > 600:
            continue
        (pos if r["toxicity"] >= 0.5 else neg).append({"text": t, "label": int(r["toxicity"] >= 0.5), "src": "civil"})
    print("available toxic/non-toxic:", len(pos), len(neg))
    n = min(N_PER_CLASS, len(pos), len(neg))
    rows = pos[:n] + neg[:n]
    rng.shuffle(rows)
    a, b = int(len(rows) * 0.8), int(len(rows) * 0.9)
    train, val, test = rows[:a], rows[a:b], rows[b:]
    hn_train = hardnegs(TRAIN_T, 1200, rng)
    toxic_gaming = [{**r, "label": 1, "src": "gamingtox"} for r in hardnegs(TOXIC_T, 300, rng)]
    hn_test = hardnegs(TEST_T, 250, rng)
    write("train", train + hn_train + toxic_gaming)  # hard negatives only ever go into train via TRAIN_T
    write("val", val)
    write("test", test)
    write("hardneg_test", hn_test)
    print("hardneg train/test:", len(hn_train), len(hn_test))
