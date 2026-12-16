"""Screen layer: capture -> frame-diff skip -> RapidOCR -> classifier -> black-box overlay.

Headless core (any OS):   python screen_filter.py --image shot.png
Live overlay (Windows):   python screen_filter.py --live [--model path\\to\\aug_norm]
Self-check:               python screen_filter.py --selfcheck
"""
import argparse
import json
import os
import re
import statistics
import time

import cv2
import numpy as np

STAGES = ("capture", "ocr", "classify", "draw")


# ---------- pure logic ----------
def changed_fraction(prev, cur, pix_thresh=25):
    """Fraction of pixels that differ by > pix_thresh between two small grayscale frames."""
    return float((cv2.absdiff(prev, cur) > pix_thresh).mean())


def small_gray(frame_bgr, width=320):
    h, w = frame_bgr.shape[:2]
    g = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    return cv2.resize(g, (width, max(1, round(h * width / w))), interpolation=cv2.INTER_AREA)


# chat "Name: message" prefix. Conservative: 2-24 name chars, no spaces, colon followed by a space and then text (so "12:30" and
# "ok:fine" stay untouched). shortcut: names with spaces / timestamps like "[12:30] Name:" are not handled; add patterns per app.
PREFIX = re.compile(r"^\s*[\w.\-\[\]]{2,24}\s?:\s+(?=\S)")


def split_line(text, box, words=()):
    """(text, box, words=[(word, x0, x1)]) -> (message_text, message_box). Drops a leading "Name: " and moves the box's left
    edge to the message start (word boxes if the first word is the prefix, else a proportional estimate)."""
    m = PREFIX.match(text)
    if not m:
        return text, box
    x0, y0, x1, y1 = box
    if len(words) > 1 and words[0][0].endswith(":") and text.lstrip().startswith(words[0][0]):
        nx = words[1][1]
    else:
        nx = x0 + (x1 - x0) * m.end() / max(1, len(text))
    return text[m.end():], (max(x0, min(int(nx), x1)), y0, x1, y1)


def merge_rows(items, gap=2.0):
    """OCR sometimes splits one visual line into several boxes. items: [(text, box, words)]. Join boxes on the same row
    (y-overlap > 50% of the smaller height, horizontal gap < gap * line height) left to right."""
    rows = []
    for it in sorted(items, key=lambda i: i[1][1] + i[1][3]):
        b = it[1]
        for r in rows:
            h = min(b[3] - b[1], r[0][1][3] - r[0][1][1])
            if min(b[3], r[0][1][3]) - max(b[1], r[0][1][1]) > 0.5 * h:
                r.append(it)
                break
        else:
            rows.append([it])
    out = []
    for r in rows:
        for t, b, w in sorted(r, key=lambda i: i[1][0]):
            if out and out[-1][3] is r and 0 <= b[0] - out[-1][1][2] < gap * min(b[3] - b[1], out[-1][1][3] - out[-1][1][1]):
                t0, b0, w0, _ = out[-1]
                out[-1] = (t0 + " " + t, (b0[0], min(b0[1], b[1]), max(b0[2], b[2]), max(b0[3], b[3])), w0 + w, r)
            else:
                out.append((t, b, list(w), r))
    return [o[:3] for o in out]


def scroll_dy(prev, cur):
    """Vertical content shift (small-frame pixels, negative = content moved up) between two small gray frames; 0 if no clear peak."""
    (_, dy), resp = cv2.phaseCorrelate(prev.astype(np.float32), cur.astype(np.float32))
    return float(dy) if resp > 0.1 else 0.0


def flag_boxes(lines, preds, pad=2):
    """lines: [(text, (x0,y0,x1,y1))]; preds: 0/1 per line -> padded boxes of flagged lines."""
    return [(x0 - pad, y0 - pad, x1 + pad, y1 + pad) for (_, (x0, y0, x1, y1)), p in zip(lines, preds) if p == 1]


class Line(str):
    """OCR'd message text. cont=True: no "Name:" prefix, so (in a chat where most lines have one) a wrapped continuation of the message above.
    A str subclass so (text, box) tuples keep working everywhere."""
    cont = False


MAX_GROUP = 4  # lines per message; stops a prefix-less screen from chaining into one blob


def group_preds(lines, classify, cache, join=True):
    """lines [(text, box)] -> 0/1 per line. A continuation line directly under the previous one (gap < 1 line height) is joined to it,
    the joined message is classified once, and every line of the message gets that prediction (so all its lines are masked).
    shortcut: wraps are detected by vertical adjacency + missing prefix only; indented/bulleted wraps with their own prefix are not."""
    order = sorted(range(len(lines)), key=lambda i: lines[i][1][1])
    groups, cur = [], None
    for i in order:
        t, b = lines[i]
        if join and cur is not None and getattr(t, "cont", False) and len(cur) < MAX_GROUP:
            pb = lines[cur[-1]][1]
            if b[1] - pb[3] < pb[3] - pb[1]:
                cur.append(i)
                continue
        cur = [i]
        groups.append(cur)
    texts = [" ".join(lines[i][0] for i in g) for g in groups]
    if len(cache) > 2000:
        cache.clear()
    need = [t for t in dict.fromkeys(texts) if t not in cache]
    cache.update(zip(need, classify(need)))
    preds = [0] * len(lines)
    for g, t in zip(groups, texts):
        for i in g:
            preds[i] = cache[t]
    return preds


def percentiles(xs):
    xs = sorted(xs)
    return statistics.median(xs), xs[min(len(xs) - 1, int(0.95 * len(xs)))]


def report(timings):
    for s in STAGES:
        xs = [t[s] for t in timings if s in t]
        if xs:
            p50, p95 = percentiles(xs)
            print(f"{s:9s} n={len(xs):4d}  p50={p50:7.1f} ms  p95={p95:7.1f} ms")
    tot = [sum(t.get(s, 0) for s in STAGES) for t in timings]
    if tot:
        p50, p95 = percentiles(tot)
        print(f"{'total':9s} n={len(tot):4d}  p50={p50:7.1f} ms  p95={p95:7.1f} ms")


# ---------- models ----------
def load_classifier(path, device=None, threshold=None):
    """threshold: P(toxic) cutoff; default = run.json "threshold" in the checkpoint if present, else plain argmax."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from evade import normalize

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if threshold is None:
        try:
            threshold = json.load(open(os.path.join(path, "run.json"))).get("threshold")
        except (OSError, ValueError):
            pass
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path).to(device).eval()
    if device == "cuda":
        model.half()

    @torch.no_grad()
    def predict(texts):
        if not texts:
            return []
        enc = tok([normalize(t) for t in texts], truncation=True, max_length=128, padding=True, return_tensors="pt").to(device)
        logits = model(**enc).logits.float()
        if threshold is None:
            return logits.argmax(-1).tolist()
        return (logits.softmax(-1)[:, 1] >= threshold).long().tolist()

    predict.threshold = threshold
    return predict


def load_ocr(side=1280, strip_prefix=True, merge=True):
    """RapidOCR PP-OCRv5 mobile: torch on GPU if available (~100 ms), else onnxruntime CPU (~600 ms). No angle classifier."""
    import torch
    from rapidocr import EngineType, ModelType, OCRVersion, RapidOCR

    gpu = torch.cuda.is_available()
    eng = EngineType.TORCH if gpu else EngineType.ONNXRUNTIME
    p = {"Det.engine_type": eng, "Rec.engine_type": eng, "Det.ocr_version": OCRVersion.PPOCRV5, "Rec.ocr_version": OCRVersion.PPOCRV5,
         "Det.model_type": ModelType.MOBILE, "Rec.model_type": ModelType.MOBILE, "Det.limit_side_len": side, "Det.limit_type": "max"}
    p["EngineConfig.torch.use_cuda" if gpu else "EngineConfig.onnxruntime.intra_op_num_threads"] = True if gpu else 4
    ocr = RapidOCR(params=p)

    def read(frame_bgr):
        r = ocr(frame_bgr, use_cls=False, return_word_box=strip_prefix)
        if r.txts is None:
            return []
        wr = r.word_results if strip_prefix and r.word_results and len(r.word_results) == len(r.txts) else [()] * len(r.txts)
        items = [(t, (int(b[:, 0].min()), int(b[:, 1].min()), int(b[:, 0].max()), int(b[:, 1].max())),
                  [(w, int(bb[0][0]), int(bb[1][0])) for w, _, bb in ws]) for t, b, ws in zip(r.txts, r.boxes, wr) if t.strip()]
        if merge:
            items = merge_rows(items)
        out = [split_line(*i) if strip_prefix else i[:2] for i in items]
        if not strip_prefix:
            return out
        pref = [bool(PREFIX.match(i[0])) for i in items]
        wrapped_chat = sum(pref) * 2 >= len(pref)  # only a chat-like frame (most lines prefixed) has continuation lines
        res = []
        for (t, b), p in zip(out, pref):
            ln = Line(t)
            ln.cont = wrapped_chat and not p
            res.append((ln, b))
        return res

    return read


class Screener:
    """Frame -> {lines, preds, boxes, timings, vy, t_cap}, or None if the frame barely changed.

    Lag reducers (chat grows at the bottom and scrolls up): only the bottom `strip` fraction is OCR'd on most frames (~3x cheaper), the
    lines above are carried over from the previous result shifted by the measured scroll velocity; every `full_every`-th frame
    is a full OCR that resets drift. strip=0 or full_every=1 gives the old full-frame-every-time behaviour.
    All boxes are in the coordinates of the frame captured at t_cap; vy (px/s, negative = up) lets a display shift them to "now".
    """

    def __init__(self, ocr, classify, diff_frac=0.02, strip=0.25, full_every=3, max_skip_s=1.0, group=True):
        self.ocr, self.classify, self.diff_frac, self.strip, self.full_every, self.max_skip_s = ocr, classify, diff_frac, strip, full_every, max_skip_s
        self.group, self.cache = group, {}  # group: classify wrapped messages as one unit (False = old per-line behaviour)
        self.prev = self.prev_t = self.state = None
        self.vy, self.n, self.last_t = 0.0, 0, 0.0

    def process(self, frame_bgr, capture_ms=0.0, t_cap=None):
        t_cap = time.time() if t_cap is None else t_cap
        g = small_gray(frame_bgr)
        prev, pt, self.prev, self.prev_t = self.prev, self.prev_t, g, t_cap
        if prev is not None and prev.shape == g.shape:
            if t_cap > pt:
                self.vy = scroll_dy(prev, g) * frame_bgr.shape[1] / g.shape[1] / (t_cap - pt)
            low = slice(int(g.shape[0] * (1 - max(self.strip, 0.25))), None)  # new text shows up at the bottom: test that strip too
            if (changed_fraction(prev, g) < self.diff_frac and changed_fraction(prev[low], g[low]) < self.diff_frac
                    and t_cap - self.last_t < self.max_skip_s):
                return None
        self.last_t = t_cap
        H = frame_bgr.shape[0]
        ys = int(H * (1 - self.strip))
        partial = self.state is not None and self.strip > 0 and self.n % self.full_every != 0 and self.state["shape"] == frame_bgr.shape
        self.n += 1
        t0 = time.perf_counter()
        if partial:
            fresh = [(t, (b[0], b[1] + ys, b[2], b[3] + ys)) for t, b in self.ocr(frame_bgr[ys:])]
            fresh = [(t, b) for t, b in fresh if b[1] >= ys + 3]  # a line cut by the crop is read from the carried-over result instead
            dy = self.vy * (t_cap - self.state["t"])
            old = [l for l in self.state["lines"] if l[1][1] + dy < ys + 3 and l[1][3] + dy > 0]
            lines = [(t, (b[0], round(b[1] + dy), b[2], round(b[3] + dy))) for t, b in old] + fresh
        else:
            lines = self.ocr(frame_bgr)
        t1 = time.perf_counter()
        preds = group_preds(lines, self.classify, self.cache, self.group)  # cached by message text, so carried-over lines cost nothing
        t2 = time.perf_counter()
        boxes = flag_boxes(lines, preds)
        t3 = time.perf_counter()
        self.state = dict(lines=lines, preds=preds, t=t_cap, shape=frame_bgr.shape)
        return dict(lines=lines, preds=preds, boxes=boxes, vy=self.vy, t_cap=t_cap, partial=partial,
                    timings=dict(capture=capture_ms, ocr=(t1 - t0) * 1e3, classify=(t2 - t1) * 1e3, draw=(t3 - t2) * 1e3))


# ---------- modes ----------
def run_image(args, screener):
    frame = cv2.imread(args.image)
    assert frame is not None, f"cannot read {args.image}"
    screener.process(frame)  # warm-up (model load / first-run kernels); also primes the diff state
    timings = []
    for _ in range(args.repeat):
        screener.prev = screener.state = None
        out = screener.process(frame)
        timings.append(out["timings"])
    for (text, box), p in zip(out["lines"], out["preds"]):
        print(f"{'FLAG' if p else 'ok  '} {box}  {text!r}")
    print(f"{len(out['boxes'])} flagged of {len(out['lines'])} lines; boxes: {out['boxes']}")
    if args.out:
        for x0, y0, x1, y1 in out["boxes"]:
            cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 0, 0), -1)
        cv2.imwrite(args.out, frame)
    report(timings)


def run_live(args, screener):
    import threading

    import mss
    from PyQt6 import QtCore, QtGui, QtWidgets

    class Overlay(QtWidgets.QWidget):
        boxes_ready = QtCore.pyqtSignal(object)

        def __init__(self, geom):
            super().__init__()
            self.setWindowFlags(QtCore.Qt.WindowType.FramelessWindowHint | QtCore.Qt.WindowType.WindowStaysOnTopHint
                                | QtCore.Qt.WindowType.Tool | QtCore.Qt.WindowType.WindowTransparentForInput)
            self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TranslucentBackground)
            self.setAttribute(QtCore.Qt.WidgetAttribute.WA_ShowWithoutActivating)
            self.setGeometry(*geom)
            self.boxes, self.t_cap, self.vy, self.draw_ms = [], 0.0, 0.0, []
            self.boxes_ready.connect(self.set_boxes)

        def set_boxes(self, v):
            self.boxes, self.t_cap, self.vy = v
            self.update()

        def paintEvent(self, _):
            t = time.perf_counter()
            p = QtGui.QPainter(self)
            k = 1 / self.devicePixelRatio()  # mss gives physical pixels, Qt wants logical
            d = self.vy * (time.time() - self.t_cap)  # the content kept scrolling since capture: shift masks along
            for x0, y0, x1, y1 in self.boxes:
                p.fillRect(QtCore.QRectF(x0 * k, (y0 + d) * k, (x1 - x0) * k, (y1 - y0) * k), QtGui.QColor(0, 0, 0))
            p.end()
            self.draw_ms.append((time.perf_counter() - t) * 1e3)

    app = QtWidgets.QApplication([])
    sct = mss.mss()
    mon = sct.monitors[args.monitor]
    ov = Overlay((mon["left"], mon["top"], mon["width"], mon["height"]))
    ov.show()
    tm = QtCore.QTimer(ov, interval=33)  # repaint continuously so extrapolated masks follow the scroll between OCR results
    tm.timeout.connect(ov.update)
    tm.start()
    if os.name == "nt":  # keep the overlay out of our own screenshots (else boxes hide the text and flicker); Win10 2004+
        import ctypes
        ctypes.windll.user32.SetWindowDisplayAffinity(int(ov.winId()), 0x11)
    stop, timings = threading.Event(), []

    def loop():
        period = 1 / args.fps
        while not stop.is_set():
            t0 = time.perf_counter()
            t_cap = time.time()
            frame = np.ascontiguousarray(np.array(sct.grab(mon))[:, :, :3])
            cap = (time.perf_counter() - t0) * 1e3
            out = screener.process(frame, cap, t_cap)
            if out:
                ov.boxes_ready.emit((out["boxes"], t_cap, out["vy"]))
                timings.append(out["timings"])
            stop.wait(max(0, period - (time.perf_counter() - t0)))

    th = threading.Thread(target=loop, daemon=True)
    th.start()
    print("Overlay running; Ctrl+C in this terminal to quit.")
    QtCore.QTimer(app).start(500)  # lets Python handle Ctrl+C
    try:
        app.exec()
    except KeyboardInterrupt:
        pass
    stop.set()
    th.join(timeout=5)
    for t, d in zip(timings, ov.draw_ms):  # paint is async, so pair draw times by order (approximate)
        t["draw"] += d
    report(timings)


def selfcheck():
    lines = [("gg wp", (0, 0, 10, 10)), ("you idiot", (0, 20, 50, 30))]
    assert flag_boxes(lines, [0, 1], pad=2) == [(-2, 18, 52, 32)]
    assert flag_boxes(lines, [0, 0]) == [] and flag_boxes([], []) == []
    a = np.zeros((100, 100), np.uint8)
    b = a.copy()
    b[:10] = 255  # 10% changed
    assert changed_fraction(a, a) == 0 and abs(changed_fraction(a, b) - 0.1) < 1e-6
    assert percentiles([1, 2, 3, 4, 100]) == (3, 100)
    # prefix stripping: message text only, box moved right (word box if available, else proportional); no prefix -> untouched
    box = (10, 5, 210, 30)
    assert split_line("Bob: hi there", box, [("Bob:", 10, 40), ("hi", 48, 60), ("there", 64, 100)]) == ("hi there", (48, 5, 210, 30))
    t, b = split_line("xXShadowXx: i hate you", box)
    assert t == "i hate you" and 10 < b[0] < 210 and b[1:] == (5, 210, 30), (t, b)
    assert split_line("Bl0xKing : hey", box)[0] == "hey" and split_line("[a]x: y", box)[0] == "y"
    for plain in ("kill the boss: now", "12:30 gg", "ok:fine", "i hate you", "Bob:", "a: hi", "you: ", "why would you do that: idiot"):
        assert split_line(plain, box) == (plain, box), plain
    # row merging: same-row boxes join (gap < 2 line heights), other rows / far boxes stay apart
    m = merge_rows([("b", (60, 0, 90, 20), []), ("a", (0, 1, 50, 21), []), ("c", (0, 40, 50, 60), []), ("far", (500, 0, 540, 20), [])])
    assert [(t, b) for t, b, _ in m] == [("a b", (0, 0, 90, 21)), ("far", (500, 0, 540, 20)), ("c", (0, 40, 50, 60))], m
    # scroll estimate: random texture moved up by 6 px -> dy about -6
    rng = np.random.default_rng(0)
    tex = cv2.GaussianBlur(rng.integers(0, 255, (200, 320), dtype=np.uint8), (5, 5), 0)
    assert abs(scroll_dy(tex, np.roll(tex, -6, axis=0)) + 6) < 1 and abs(scroll_dy(tex, tex)) < 1e-6
    # Screener strip merge with fake OCR: line scrolls up 28 px/s; strip frame must keep the carried-over line, shifted
    state = {"y": 100}
    frame = np.zeros((200, 320, 3), np.uint8)

    class FakeOcr:
        def __call__(self, f):  # full frame -> 2 lines; strip crop -> only what falls inside the crop
            ys = 200 - f.shape[0]
            L = [("old line", (0, state["y"], 50, state["y"] + 20)), ("new line", (0, state["y"] + 40, 50, state["y"] + 60))]
            return [(t, (b[0], b[1] - ys, b[2], b[3] - ys)) for t, b in L if b[1] - ys >= 0]

    sc = Screener(FakeOcr(), lambda ts: [int("new" in t) for t in ts], diff_frac=0.0, strip=0.25, full_every=3)
    o1 = sc.process(frame, t_cap=0.0)
    assert not o1["partial"] and o1["boxes"] == [(-2 + 0, 138, 52, 162)] and len(o1["lines"]) == 2
    state["y"] = 100  # nothing moved; second frame is strip-only (strip starts at y=150): "new line" at 140 is above it -> carried over
    o2 = sc.process(frame, t_cap=0.1)
    assert o2["partial"] and len(o2["lines"]) == 2 and o2["boxes"] == o1["boxes"], o2
    # wrapped messages: continuation lines join the message above and share its prediction; unrelated lines stay separate
    def mk(t, y, cont):
        ln = Line(t)
        ln.cont = cont
        return ln, (0, y, 100, y + 20)

    seen = []
    cl = lambda ts: [seen.append(t) or int("kill" in t and "you" in t) for t in ts]
    wrapped = [mk("i will kill", 0, False), mk("you tonight", 22, True), mk("gg wp", 44, False), mk("kill the boss", 66, False)]
    assert group_preds(wrapped, cl, {}) == [1, 1, 0, 0] and "i will kill you tonight" in seen
    assert group_preds(wrapped, cl, {}, join=False) == [0, 0, 0, 0]  # old per-line behaviour misses the split threat
    assert group_preds([mk("kill", 0, False), mk("you", 80, True)], cl, {}) == [0, 0]  # far apart: not a continuation
    assert group_preds([mk("a", 0, True), mk("b", 22, True), mk("c", 44, True), mk("d", 66, True), mk("e", 88, True)], lambda ts: [len(t) for t in ts], {}) == [7, 7, 7, 7, 1]  # MAX_GROUP
    print("selfcheck ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", help="headless: run the pipeline on a PNG")
    ap.add_argument("--live", action="store_true", help="capture screen + PyQt6 overlay")
    ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--model", default="checkpoints/aug_norm")
    ap.add_argument("--device", help="classifier device (default cuda if available)")
    ap.add_argument("--out", help="--image: save PNG with black boxes drawn")
    ap.add_argument("--repeat", type=int, default=5, help="--image: timed repetitions")
    ap.add_argument("--fps", type=float, default=4)
    ap.add_argument("--monitor", type=int, default=1)
    ap.add_argument("--diff-frac", type=float, default=0.02)
    args = ap.parse_args()
    if args.selfcheck:
        selfcheck()
    elif args.image or args.live:
        cv2.setNumThreads(2)
        s = Screener(load_ocr(), load_classifier(args.model, args.device), args.diff_frac)
        (run_live if args.live else run_image)(args, s)
    else:
        ap.print_help()
