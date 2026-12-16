"""Benchmark the screen_filter pipeline against mock_chat.py (synthetic chat with ground truth).

One command:  DISPLAY=:0 .venv-screen/bin/python bench_screen.py --model checkpoints/aug_norm
Writes results/results_screen.md. Capture is the mock widget's own render() (mss returns black under WSLg, see md header).
Masks are the pipeline's output boxes, matched to ground-truth lines by geometry + time (no visual overlay is used).
"""
import argparse
import json
import os
import platform
import statistics
import threading
import time

os.environ.setdefault("DISPLAY", ":0")
import numpy as np
from PyQt6 import QtCore, QtGui, QtWidgets

from mock_chat import LABELS, ChatWindow

H_TOL = 8  # seconds at the end of a run whose lines are excluded (too little time to be processed)


# ---- the only place that touches screen_filter's API ----
def build_pipeline(model, diff_frac=0.02, legacy=False):
    """legacy=True: pre-lag-fix behaviour (full-frame OCR every frame, no prefix strip / row merge) for before/after runs."""
    import screen_filter as sf
    desc = "RapidOCR PP-OCRv5 mobile (torch GPU if CUDA available, else onnxruntime CPU)"
    if legacy:
        s = sf.Screener(sf.load_ocr(strip_prefix=False, merge=False), sf.load_classifier(model), diff_frac, strip=0)
    else:
        s = sf.Screener(sf.load_ocr(), sf.load_classifier(model), diff_frac)
    return (lambda frame, t_cap=None: s.process(frame, 0.0, t_cap)), desc


# ---- analysis (pure) ----
def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else float("nan")


def analyze(gt, frames, t_end, line_h, win_h, compensate=True):
    """gt: ground-truth line dicts; frames: dicts(t_cap, t_emit, lines=[(text,box)], preds, boxes)."""
    out = {l: dict(n=0, read=0, blocked=0) for l in LABELS}
    lat, aligned = [], []
    for g in gt:
        if g["t_appear"] > t_end - H_TOL:
            continue
        o = out[g["label"]]
        o["n"] += 1
        t_block, read = None, False
        for f in frames:
            top = g["y0"] - g["speed"] * (f["t_cap"] - g["t_appear"])
            if f["t_cap"] < g["t_appear"] or top < 0 or top + line_h > win_h:
                continue  # not fully visible in this frame
            hit = [i for i, (_, b) in enumerate(f["lines"]) if top <= (b[1] + b[3]) / 2 <= top + line_h]
            read = read or bool(hit)
            if any(f["preds"][i] for i in hit) and t_block is None:
                t_block, bf = f["t_emit"], (f, top, [f["lines"][i][1] for i in hit if f["preds"][i]])
        o["read"] += read
        if t_block is not None:
            o["blocked"] += 1
            if g["label"] in ("toxic", "evaded"):
                lat.append(t_block - g["t_appear"])
                f, _, bx = bf
                y_now = g["y0"] - g["speed"] * (t_block - g["t_appear"])  # where the line is when the mask is shown
                b = bx[0]
                d = f.get("vy", 0.0) * (t_block - f["t_cap"]) if compensate else 0.0  # the display shifts masks by measured scroll velocity
                b = (b[0], b[1] + d, b[2], b[3] + d)
                ov = max(0, min(b[3] + 2, y_now + line_h) - max(b[1] - 2, y_now)) / line_h
                aligned.append(ov >= 0.5)
    return out, lat, aligned


def run_one(rate, msgs, pipe, args, seed):
    process, _ = pipe
    log = os.path.join(args.workdir, f"gt_rate{rate}.jsonl")
    win = ChatWindow(rate, msgs / rate, log, seed)
    win.show()
    frames, grabbed = [], []
    req, done, holder, stop = threading.Event(), threading.Event(), {}, threading.Event()

    class Grabber(QtCore.QObject):
        @QtCore.pyqtSlot()
        def grab(self):
            img = win.grab().toImage().convertToFormat(QtGui.QImage.Format.Format_RGB888)
            a = np.frombuffer(img.constBits().asstring(img.sizeInBytes()), np.uint8).reshape(img.height(), img.bytesPerLine())[:, :img.width() * 3]
            holder["f"], holder["t"] = np.ascontiguousarray(a.reshape(img.height(), img.width(), 3)[:, :, ::-1]), time.time()
            done.set()

    g = Grabber()

    def loop():
        period = 1 / args.fps
        while not stop.is_set():
            t0 = time.time()
            done.clear()
            QtCore.QMetaObject.invokeMethod(g, "grab", QtCore.Qt.ConnectionType.QueuedConnection)
            if not done.wait(2):
                break
            frame, t_cap = holder["f"], holder["t"]
            out = process(frame, t_cap)
            if out:
                frames.append(dict(t_cap=t_cap, t_emit=time.time(), lines=out["lines"], preds=out["preds"], boxes=out["boxes"], vy=out["vy"],
                                   t0=t0, timings=out["timings"], img=frame if len(grabbed) < args.gif_frames else None))
                if frames[-1]["img"] is not None:
                    grabbed.append(1)
            stop.wait(max(0, period - (time.time() - t0)))

    th = threading.Thread(target=loop, daemon=True)
    win.start()
    t_start = win.t0
    th.start()
    QtWidgets.QApplication.instance().exec()  # returns when ChatWindow quits at duration
    stop.set()
    th.join(timeout=60)
    win.hide()
    gt = [json.loads(l) for l in open(log)]
    out, lat, aligned = analyze(gt, frames, t_start + msgs / rate, win.lines[0]["line_h"], win.height(), not args.legacy)
    wall = [f["t_emit"] - f["t0"] for f in frames]
    return dict(rate=rate, out=out, lat=lat, aligned=aligned, wall=wall, nframes=len(frames),
                span=t_start and (time.time() - t_start), stages=[f["timings"] for f in frames]), frames


def fmt_row(r):
    o = r["out"]
    rate = lambda l, k: f"{100 * o[l][k] / o[l]['n']:.0f}%" if o[l]["n"] else "n/a"
    nread = sum(o[l]["read"] for l in LABELS)
    ntot = sum(o[l]["n"] for l in LABELS)
    ns = "/".join(str(o[l]["n"]) for l in LABELS)
    lat = f"{pct(r['lat'], .5):.1f} / {pct(r['lat'], .95):.1f} s" if r["lat"] else "n/a"
    al = f"{100 * sum(r['aligned']) / len(r['aligned']):.0f}%" if r["aligned"] else "n/a"
    return (f"| {r['rate']} | {ns} | {rate('toxic', 'blocked')} | {rate('evaded', 'blocked')} | {rate('benign', 'blocked')} | "
            f"{rate('gaming', 'blocked')} | {100 * (1 - nread / ntot):.0f}% | {lat} | {al} | "
            f"{pct(r['wall'], .5) * 1e3:.0f} / {pct(r['wall'], .95) * 1e3:.0f} ms | {r['nframes']} |")


def save_gif(frames, path):
    import cv2
    from PIL import Image
    ims = []
    for f in frames:
        if f["img"] is None:
            continue
        im = f["img"].copy()
        for x0, y0, x1, y1 in f["boxes"]:
            cv2.rectangle(im, (x0 - 2, y0 - 2), (x1 + 2, y1 + 2), (0, 0, 0), -1)
        ims.append(Image.fromarray(im[:, :, ::-1]).resize((400, 350)).quantize(32))
    if ims:
        ims[0].save(path, save_all=True, append_images=ims[1:], duration=700, loop=0, optimize=True)
    return len(ims)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="checkpoints/aug_norm")
    ap.add_argument("--rates", type=float, nargs="+", default=[0.5, 1, 2, 4])
    ap.add_argument("--msgs", type=int, default=160, help="messages per rate (run lasts msgs/rate seconds)")
    ap.add_argument("--legacy", action="store_true", help="old pipeline (full OCR every frame, no prefix strip/merge, no scroll compensation)")
    ap.add_argument("--fps", type=float, default=8, help="max capture rate; actual rate is limited by OCR")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gif", default="media/demo.gif")
    ap.add_argument("--gif-frames", type=int, default=40)
    ap.add_argument("--workdir", default=os.environ.get("TMPDIR", "/tmp"))
    ap.add_argument("--out", default="results/results_screen.md")
    args = ap.parse_args()
    app = QtWidgets.QApplication([])
    platform_name = app.platformName()
    pipe = build_pipeline(args.model, legacy=args.legacy)
    warm = np.full((560, 640, 3), 30, np.uint8)
    pipe[0](warm)  # warm-up: model load / first-run kernels
    rows, gif_frames = [], None
    for i, rate in enumerate(args.rates):
        r, frames = run_one(rate, args.msgs, pipe, args, args.seed)
        print(fmt_row(r), flush=True)
        rows.append(fmt_row(r))
        if i == min(1, len(args.rates) - 1) and args.gif:
            gif_frames = frames
    import torch
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (CPU)"
    stage = {s: statistics.median([t[s] for t in r["stages"] if s in t]) for s in ("capture", "ocr", "classify", "draw")} if r["stages"] else {}
    n_gif = save_gif(gif_frames, args.gif) if gif_frames and args.gif else 0
    md = f"""# Screen-layer benchmark (synthetic mock chat)

Generated by `bench_screen.py` ({time.strftime('%Y-%m-%d %H:%M')}). All lines are synthetic (`mock_chat.py`, seed {args.seed}); no real chat.

- CPU: {platform.processor() or 'n/a'} / {[l.split(':')[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name')][0]}; classifier GPU: {gpu}
- OCR backend: {pipe[1]} (see `screen_filter.load_ocr`)
- Classifier checkpoint: `{args.model}`
- Qt platform: `{platform_name}`; capture = the mock window's `render()` grab (mss grabs only black under WSLg/XWayland, so real screen capture was not benchmarked). Overlay window not used; masks are the pipeline's output boxes.
- Capture loop max {args.fps} fps; frame-diff skip (2%) active; pipeline: {'legacy (full OCR every frame)' if args.legacy else 'strip-first OCR (bottom 25% on 2 of 3 frames), prefix strip, row merge, scroll-compensated masks'}. Each rate runs {args.msgs} messages (mix benign 20 / gaming 30 / toxic 25 / evaded 25 %); lines in the last {H_TOL}s are excluded.
- Last-run median per-stage ms (from screen_filter timings): {', '.join(f'{k} {v:.0f}' for k, v in stage.items())}

Matching: a ground-truth line is "read" if some OCR box centre falls in its expected y-span at the frame's capture time (geometry only, OCR text correctness not checked); "blocked" if a read box was flagged. Latency = first emitted flagged mask minus the time the line appeared. "Mask aligned" = the mask still overlaps >=50% of the line at the time it is shown (chat scrolls while OCR runs).

| msgs/s | lines/label (benign/gaming/toxic/evaded) | toxic blocked | evaded blocked | benign false-block | gaming false-block | OCR miss (any label) | detect-to-mask p50 / p95 | mask aligned | per-frame latency p50 / p95 | frames processed |
|---|---|---|---|---|---|---|---|---|---|---|
""" + "\n".join(rows) + "\n"
    open(args.out, "w").write(md)
    print(md)
    if n_gif:
        print(f"wrote {args.gif} ({n_gif} frames)")


if __name__ == "__main__":
    main()
