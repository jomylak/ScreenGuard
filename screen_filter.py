"""Screen layer: capture -> frame-diff skip -> RapidOCR -> classifier -> black-box overlay.

Headless core (any OS):   python screen_filter.py --image shot.png
Live overlay (Windows):   python screen_filter.py --live [--model path\\to\\aug_norm]
Self-check:               python screen_filter.py --selfcheck
"""
import argparse
import os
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


def flag_boxes(lines, preds, pad=2):
    """lines: [(text, (x0,y0,x1,y1))]; preds: 0/1 per line -> padded boxes of flagged lines."""
    return [(x0 - pad, y0 - pad, x1 + pad, y1 + pad) for (_, (x0, y0, x1, y1)), p in zip(lines, preds) if p == 1]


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
def load_classifier(path, device=None):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from evade import normalize

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path).to(device).eval()
    if device == "cuda":
        model.half()

    @torch.no_grad()
    def predict(texts):
        if not texts:
            return []
        enc = tok([normalize(t) for t in texts], truncation=True, max_length=128, padding=True, return_tensors="pt").to(device)
        return model(**enc).logits.argmax(-1).tolist()

    return predict


def load_ocr(side=1280):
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
        r = ocr(frame_bgr, use_cls=False)
        if r.txts is None:
            return []
        return [(t, (int(b[:, 0].min()), int(b[:, 1].min()), int(b[:, 0].max()), int(b[:, 1].max())))
                for t, b in zip(r.txts, r.boxes) if t.strip()]

    return read


class Screener:
    """Frame -> {lines, preds, boxes, timings}, or None if the frame barely changed."""

    def __init__(self, ocr, classify, diff_frac=0.02):
        self.ocr, self.classify, self.diff_frac, self.prev = ocr, classify, diff_frac, None

    def process(self, frame_bgr, capture_ms=0.0):
        g = small_gray(frame_bgr)
        prev, self.prev = self.prev, g
        if prev is not None and prev.shape == g.shape and changed_fraction(prev, g) < self.diff_frac:
            return None
        t0 = time.perf_counter()
        lines = self.ocr(frame_bgr)
        t1 = time.perf_counter()
        preds = self.classify([t for t, _ in lines])
        t2 = time.perf_counter()
        boxes = flag_boxes(lines, preds)
        t3 = time.perf_counter()
        return dict(lines=lines, preds=preds, boxes=boxes,
                    timings=dict(capture=capture_ms, ocr=(t1 - t0) * 1e3, classify=(t2 - t1) * 1e3, draw=(t3 - t2) * 1e3))


# ---------- modes ----------
def run_image(args, screener):
    frame = cv2.imread(args.image)
    assert frame is not None, f"cannot read {args.image}"
    screener.process(frame)  # warm-up (model load / first-run kernels); also primes the diff state
    screener.prev = None
    timings = []
    for _ in range(args.repeat):
        screener.prev = None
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
        boxes_ready = QtCore.pyqtSignal(list)

        def __init__(self, geom):
            super().__init__()
            self.setWindowFlags(QtCore.Qt.WindowType.FramelessWindowHint | QtCore.Qt.WindowType.WindowStaysOnTopHint
                                | QtCore.Qt.WindowType.Tool | QtCore.Qt.WindowType.WindowTransparentForInput)
            self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TranslucentBackground)
            self.setAttribute(QtCore.Qt.WidgetAttribute.WA_ShowWithoutActivating)
            self.setGeometry(*geom)
            self.boxes, self.draw_ms = [], []
            self.boxes_ready.connect(self.set_boxes)

        def set_boxes(self, boxes):
            self.boxes = boxes
            self.update()

        def paintEvent(self, _):
            t = time.perf_counter()
            p = QtGui.QPainter(self)
            k = 1 / self.devicePixelRatio()  # mss gives physical pixels, Qt wants logical
            for x0, y0, x1, y1 in self.boxes:
                p.fillRect(QtCore.QRectF(x0 * k, y0 * k, (x1 - x0) * k, (y1 - y0) * k), QtGui.QColor(0, 0, 0))
            p.end()
            self.draw_ms.append((time.perf_counter() - t) * 1e3)

    app = QtWidgets.QApplication([])
    sct = mss.mss()
    mon = sct.monitors[args.monitor]
    ov = Overlay((mon["left"], mon["top"], mon["width"], mon["height"]))
    ov.show()
    if os.name == "nt":  # keep the overlay out of our own screenshots (else boxes hide the text and flicker); Win10 2004+
        import ctypes
        ctypes.windll.user32.SetWindowDisplayAffinity(int(ov.winId()), 0x11)
    stop, timings = threading.Event(), []

    def loop():
        period = 1 / args.fps
        while not stop.is_set():
            t0 = time.perf_counter()
            frame = np.ascontiguousarray(np.array(sct.grab(mon))[:, :, :3])
            cap = (time.perf_counter() - t0) * 1e3
            out = screener.process(frame, cap)
            if out:
                ov.boxes_ready.emit(out["boxes"])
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
