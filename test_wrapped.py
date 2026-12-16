import json, random, sys
sys.path.insert(0, ".")
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import screen_filter as sf
from evade import evade

FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 20)
W, PITCH, MAXW, PER = 620, 30, 400, 8      # frame width, line pitch (same inside and between messages), wrap width px, msgs/frame
rng = random.Random(1)
g = json.load(open("gaming_test.json"))
names = ["MiaPlays", "noobmaster", "xXShadowXx", "PixelPete", "swiftNinja", "LunaFox", "RexTheGreat", "tryhard99"]
msgs = [(t, "toxic") for t in g["toxic"]] + [(evade(t, rng), "evaded") for t in g["toxic"]] + [(t, "benign") for t in g["benign"] if len(t.split()) >= 5]
rng.shuffle(msgs)
nm = [rng.choice(names) for _ in msgs]  # fixed name per message so both modes see identical images

def wrap(name, text):
    words, lines, cur = text.split(), [], f"{name}: "
    for w in words:
        if lines == [] and cur.endswith(": ") and cur == f"{name}: ":
            cur += w; continue
        if FONT.getlength(cur + " " + w) > MAXW:
            lines.append(cur); cur = w
        else:
            cur += " " + w
    lines.append(cur)
    return lines

ocr, clf = sf.load_ocr(), sf.load_classifier("checkpoints/v3_aug_norm")
res = {m: {k: [0, 0, 0] for k in ("toxic", "evaded", "benign")} for m in ("per-line (old)", "grouped (new)")}  # [n, any masked, all masked]
for mode, group in (("per-line (old)", False), ("grouped (new)", True)):
    sc = sf.Screener(ocr, clf, diff_frac=0.0, strip=0.0, group=group)
    for i in range(0, len(msgs) - PER + 1, PER):
        batch = msgs[i:i + PER]
        img = Image.new("RGB", (W, 20 + PER * 3 * PITCH), (20, 22, 30)); d = ImageDraw.Draw(img)
        y, spans = 10, []
        for text, lab in batch:
            ls = wrap(nm[i + len(spans)], text)
            ys = []
            for l in ls:
                d.text((12, y), l, font=FONT, fill=(230, 230, 235)); ys.append((y, y + 24)); y += PITCH
            spans.append((lab, ys))
        frame = np.array(img)[:, :, ::-1].copy()
        out = sc.process(frame[: y + 10], t_cap=float(i))
        boxes = out["boxes"]
        cov = lambda ys0, ys1: any(min(b[3], ys1) - max(b[1], ys0) > 0.5 * (ys1 - ys0) for b in boxes)
        for lab, ys in spans:
            if len(ys) < 2:
                continue  # only messages that actually wrapped
            hit = [cov(a, b) for a, b in ys]
            r = res[mode][lab]; r[0] += 1; r[1] += any(hit); r[2] += all(hit)
for mode, r in res.items():
    print(mode)
    for lab, (n, anym, allm) in r.items():
        print(f"  {lab:7} wrapped msgs n={n:3d}  any line masked {100*anym/max(n,1):5.1f}%   ALL lines masked {100*allm/max(n,1):5.1f}%")
