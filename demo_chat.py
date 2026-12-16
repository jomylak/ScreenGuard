"""Watchable demo: two-pane synthetic chat. Left = raw feed, right = filtered feed (flagged lines blacked out by the window itself).
The filter pipeline (render right pane -> RapidOCR -> classifier) runs in a background thread at up to 10 fps; masks are anchored to
message ids (OCR box y at capture time -> id) so they scroll with the line. No mss, no click-through overlay. Synthetic data only.

  .venv-screen/bin/python demo_chat.py --model checkpoints/aug_norm                         # live
  .venv-screen/bin/python demo_chat.py --model checkpoints/aug_norm --record out.mp4 --seconds 45
"""
import argparse
import json
import os
import random
import statistics
import threading
import time

os.environ.setdefault("DISPLAY", ":0")
import numpy as np
from PyQt6 import QtCore, QtGui, QtWidgets

from mock_chat import LINE_H, make_message

PW, PH, TOP, BOT = 620, 640, 44, 36  # pane size, header, stats strip
WW, WH = 2 * PW + 40, TOP + PH + BOT  # 1280 x 720


def map_boxes(boxes, snap):
    """boxes [(x0,y0,x1,y1)] + snapshot [(id, y_top)] taken at capture time -> {id: (x0,x1)} by box-centre y."""
    out = {}
    for x0, y0, x1, y1 in boxes:
        c = (y0 + y1) / 2
        for mid, y in snap:
            if y <= c < y + LINE_H:
                a, b = out.get(mid, (x0, x1))
                out[mid] = (min(a, x0), max(b, x1))
    return out


class Feed:
    def __init__(self, rate, seed):
        self.rate, self.rng, self.gt = rate, random.Random(seed), json.load(open("gaming_test.json"))
        self.lines, self.n, self.t0 = [], 0, time.time()
        self.next_spawn = self.t0
        self.masks = {}  # id -> (x0, x1, t_set)

    def update(self, now):
        while now >= self.next_spawn:
            name, text, label = make_message(self.rng, self.gt)
            self.lines.append(dict(id=self.n, name=name, text=text, label=label, t=self.next_spawn))
            self.n += 1
            self.next_spawn += 1 / self.rate
        self.lines = [m for m in self.lines if self.y(m, now) > -2 * LINE_H]

    def y(self, m, now):
        return PH - LINE_H - self.rate * LINE_H * (now - m["t"])


class Pane(QtWidgets.QWidget):
    def __init__(self, feed, masked):
        super().__init__()
        self.feed, self.masked = feed, masked
        self.setFixedSize(PW, PH)
        self.font_ = QtGui.QFont("DejaVu Sans", 13)

    def paintEvent(self, _):
        p = QtGui.QPainter(self)
        p.fillRect(self.rect(), QtGui.QColor(24, 26, 32))
        p.setFont(self.font_)
        now = time.time()
        for m in list(self.feed.lines):
            y = self.feed.y(m, now)
            r = QtCore.QRectF(8, y, PW - 16, LINE_H)
            p.setPen(QtGui.QColor(110, 190, 255))
            name = m["name"] + ": "
            p.drawText(r, QtCore.Qt.AlignmentFlag.AlignVCenter, name)
            off = p.fontMetrics().horizontalAdvance(name)
            p.setPen(QtGui.QColor(235, 235, 235))
            p.drawText(r.adjusted(off, 0, 0, 0), QtCore.Qt.AlignmentFlag.AlignVCenter, m["text"])
            if self.masked and m["id"] in self.feed.masks:
                x0, x1, _ = self.feed.masks[m["id"]]
                p.fillRect(QtCore.QRectF(x0 - 2, y + 1, x1 - x0 + 4, LINE_H - 2), QtGui.QColor(0, 0, 0))
        p.end()


class Demo(QtWidgets.QWidget):
    found = QtCore.pyqtSignal(object, float)

    def __init__(self, rate, seed):
        super().__init__()
        self.feed = Feed(rate, seed)
        self.found.connect(self.apply_masks)
        self.raw, self.filt = Pane(self.feed, False), Pane(self.feed, True)
        self.setFixedSize(WW, WH)
        self.setWindowTitle("safescreen demo")
        self.stats = dict(ocr_ms=0.0, fps=0.0, blocked=0)
        self.delays, self.frames_t = [], []
        self.raw.setParent(self), self.filt.setParent(self)
        self.raw.move(0, TOP), self.filt.move(PW + 40, TOP)
        self.timer = QtCore.QTimer(self, interval=33)
        self.timer.timeout.connect(self.tick)
        self.timer.start()

    def tick(self):
        now = time.time()
        self.feed.update(now)
        self.frames_t = [t for t in self.frames_t if now - t < 1] + [now]
        self.stats["fps"] = len(self.frames_t)
        self.update()

    @QtCore.pyqtSlot(object)
    def snapshot(self, holder):  # GUI thread: render the filtered pane's own content (mask layer off) + id/y snapshot
        now = time.time()
        img = QtGui.QImage(PW, PH, QtGui.QImage.Format.Format_RGB888)
        self.filt.masked = False
        self.filt.render(img)
        self.filt.masked = True
        a = np.frombuffer(img.constBits().asstring(img.sizeInBytes()), np.uint8).reshape(PH, img.bytesPerLine())[:, :PW * 3]
        holder["frame"] = np.ascontiguousarray(a.reshape(PH, PW, 3)[:, :, ::-1])
        holder["snap"] = [(m["id"], self.feed.y(m, now)) for m in self.feed.lines]
        holder["t"] = now
        holder["ev"].set()

    def apply_masks(self, found, ms):
        t = time.time()
        for mid, (x0, x1) in found.items():
            if mid not in self.feed.masks:
                self.feed.masks[mid] = (x0, x1, t)
                m = next((m for m in self.feed.lines if m["id"] == mid), None)
                if m:
                    self.delays.append(t - m["t"])
        self.stats.update(ocr_ms=ms, blocked=len(self.feed.masks))

    def paintEvent(self, _):
        p = QtGui.QPainter(self)
        p.fillRect(self.rect(), QtGui.QColor(12, 13, 17))
        p.setPen(QtGui.QColor(200, 200, 200))
        p.setFont(QtGui.QFont("DejaVu Sans", 14, QtGui.QFont.Weight.Bold))
        p.drawText(QtCore.QRect(0, 0, PW, TOP), QtCore.Qt.AlignmentFlag.AlignCenter, "RAW FEED (what players see)")
        p.drawText(QtCore.QRect(PW + 40, 0, PW, TOP), QtCore.Qt.AlignmentFlag.AlignCenter, "FILTERED FEED (OCR + classifier)")
        p.setFont(QtGui.QFont("DejaVu Sans Mono", 11))
        s = self.stats
        p.drawText(QtCore.QRect(12, TOP + PH, WW - 24, BOT), QtCore.Qt.AlignmentFlag.AlignVCenter,
                   f"lines seen {self.feed.n:4d}   blocked {s['blocked']:4d}   ui fps {s['fps']:2.0f}   last OCR+classify {s['ocr_ms']:5.0f} ms")
        p.end()


def pipeline_loop(win, process, stop, pipe_fps=10):
    holder = dict(ev=threading.Event())
    while not stop.is_set():
        t0 = time.time()
        holder["ev"].clear()
        QtCore.QMetaObject.invokeMethod(win, "snapshot", QtCore.Qt.ConnectionType.QueuedConnection, QtCore.Q_ARG(object, holder))
        if not holder["ev"].wait(2):
            continue
        out = process(holder["frame"], 0.0, holder["t"])
        found = map_boxes(out["boxes"], holder["snap"])
        ms = out["timings"]["ocr"] + out["timings"]["classify"]  # strip-only frames are ~3x cheaper than full ones
        win.found.emit(found, ms)
        stop.wait(max(0, 1 / pipe_fps - (time.time() - t0)))


def selfcheck():
    snap = [(1, 100.0), (2, 128.0), (3, 156.0)]
    assert map_boxes([(10, 130, 200, 150)], snap) == {2: (10, 200)}
    assert map_boxes([(10, 300, 20, 310)], snap) == {}
    print("demo_chat selfcheck ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="checkpoints/aug_norm")
    ap.add_argument("--rate", type=float, default=1.5, help="messages/second")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--record", help="write H.264 MP4 of the whole window (grabbed with QWidget.grab at 30 fps)")
    ap.add_argument("--seconds", type=float, default=45)
    ap.add_argument("--selfcheck", action="store_true")
    a = ap.parse_args()
    if a.selfcheck:
        return selfcheck()
    import screen_filter as sf
    scr = sf.Screener(sf.load_ocr(), sf.load_classifier(a.model), diff_frac=0.0)  # diff skip off here (constant scroll); the live loop uses the strip-aware diff + 1 s max skip
    scr.process(np.zeros((PH, PW, 3), np.uint8))  # warm-up
    app = QtWidgets.QApplication([])
    win = Demo(a.rate, a.seed)
    win.show()
    print("QPA platform:", app.platformName())
    stop = threading.Event()
    th = threading.Thread(target=pipeline_loop, args=(win, scr.process, stop), daemon=True)
    th.start()
    if a.record:
        import imageio
        wr = imageio.get_writer(a.record, fps=30, codec="libx264", quality=None, macro_block_size=1,
                                ffmpeg_params=["-crf", "27", "-preset", "veryfast"])
        st = dict(t0=time.time(), n=0, grabs=0)

        def rec():
            el = time.time() - st["t0"]
            img = win.grab().toImage().convertToFormat(QtGui.QImage.Format.Format_RGB888)
            f = np.frombuffer(img.constBits().asstring(img.sizeInBytes()), np.uint8).reshape(img.height(), img.bytesPerLine())[:, :img.width() * 3]
            f = f.reshape(img.height(), img.width(), 3)
            st["grabs"] += 1
            while st["n"] < el * 30:  # keep video time == wall time even if a grab is late (duplicates the frame)
                wr.append_data(f)
                st["n"] += 1
            if el >= a.seconds:
                rt.stop()
                app.quit()

        rt = QtCore.QTimer(win, interval=33)
        rt.timeout.connect(rec)
        rt.start()
    app.exec()
    stop.set()
    th.join(timeout=5)
    if a.record:
        wr.close()
        print(f"recorded {st['n']} video frames, {st['grabs']} real grabs in {a.seconds}s -> grab fps {st['grabs'] / a.seconds:.1f}; "
              f"{os.path.getsize(a.record) / 1e6:.2f} MB")
    d = win.delays
    if d:
        q = sorted(d)
        print(f"mask delay after line appears (n={len(d)}): mean {statistics.mean(d) * 1e3:.0f} ms, p50 {q[len(q) // 2] * 1e3:.0f} ms, "
              f"p95 {q[int(.95 * (len(q) - 1))] * 1e3:.0f} ms, max {q[-1] * 1e3:.0f} ms")
    lab = {m: 0 for m in ("benign", "gaming", "toxic", "evaded")}
    tot = dict(lab)
    for m in win.feed.lines:  # only lines still on screen have labels; bounded sample
        tot[m["label"]] += 1
        lab[m["label"]] += m["id"] in win.feed.masks
    print("on-screen at end, masked/total by label:", {k: f"{lab[k]}/{tot[k]}" for k in lab})
    print(f"UI fps (last second): {win.stats['fps']:.0f}; lines {win.feed.n}, blocked {len(win.feed.masks)}")
    os._exit(0)  # torch/RapidOCR threads can hang interpreter shutdown


if __name__ == "__main__":
    main()
