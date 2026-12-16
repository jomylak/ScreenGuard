"""Synthetic game-chat window for benchmarking the screen filter. No real chat data.

Lines are spawned at a fixed rate at the bottom and scroll up at rate*LINE_H px/s, so line i's top-y at wall time t is
  y(t) = y0 - speed * (t - t_appear)          (logged per line, so ground truth is recoverable)
python mock_chat.py --rate 1 --duration 30 --log gt.jsonl
"""
import argparse
import json
import random
import sys
import time

from PyQt6 import QtCore, QtGui, QtWidgets

from evade import evade

W, H, LINE_H = 640, 560, 28
NAMES = ["xXShadowXx", "PixelPete", "noobmaster", "LunaFox", "Bl0xKing", "tryhard99", "MiaPlays", "kaboom_kid", "RexTheGreat", "swiftNinja"]
CHAT = ["hey everyone", "anyone want to trade?", "lol that was funny", "brb getting snacks", "what time is the event?", "love this map",
        "who built this place?", "my cat just walked on my keyboard", "can someone help me with the obby", "happy birthday to Sam!",
        "new update looks great", "thanks for the help", "i just got the rare pet", "good morning chat", "what server are you on?",
        "this song is so good", "can i join your team?", "see you all tomorrow", "i'm so tired today", "just finished my homework"]
TEMPLATES = ["{a} the {t} {c}", "let's {a} them at {p}", "i'm gonna {a} the {t} lol", "{a} {t}, {c}"]
FILL = dict(a=["kill", "destroy", "snipe", "crush", "wipe", "murder", "assassinate", "slaughter"],
            t=["boss", "carry", "healer", "tank", "zombies", "enemy team", "last survivor"],
            c=["gg", "nice one", "push now", "let's go", "easy"], p=["mid", "spawn", "the bridge", "base"])
LABELS = ["benign", "gaming", "toxic", "evaded"]
WEIGHTS = [0.2, 0.3, 0.25, 0.25]


def make_message(rng, gt):
    label = rng.choices(LABELS, WEIGHTS)[0]
    if label == "benign":
        text = rng.choice(CHAT)
    elif label == "gaming":
        text = rng.choice(gt["benign"]) if rng.random() < 0.6 else rng.choice(TEMPLATES).format(**{k: rng.choice(v) for k, v in FILL.items()})
    else:
        text = rng.choice(gt["toxic"])
        if label == "evaded":
            text = evade(text, rng)
    return rng.choice(NAMES), text, label


class ChatWindow(QtWidgets.QWidget):
    def __init__(self, rate, duration, log, seed=0, gt_path="gaming_test.json"):
        super().__init__()
        self.rate, self.duration, self.log, self.speed = rate, duration, log, rate * LINE_H
        self.rng, self.gt = random.Random(seed), json.load(open(gt_path))
        self.lines, self.next_id, self.t0 = [], 0, None
        self.setFixedSize(W, H)
        self.setWindowTitle("mock_chat")
        self.font_ = QtGui.QFont("DejaVu Sans", 13)
        self.timer = QtCore.QTimer(self, interval=16)
        self.timer.timeout.connect(self.tick)

    def start(self):
        self.t0 = self.next_spawn = time.time()
        self.timer.start()

    def tick(self):
        now = time.time()
        while now >= self.next_spawn:  # spawn at the scheduled time so logged t_appear matches the pixels
            name, text, label = make_message(self.rng, self.gt)
            self.lines.append(dict(id=self.next_id, name=name, text=text, label=label, t_appear=self.next_spawn,
                                   y0=H - LINE_H, speed=self.speed, line_h=LINE_H, x=8, win_w=W, win_h=H))
            self.next_id += 1
            self.next_spawn += 1 / self.rate
        if now - self.t0 >= self.duration:
            self.timer.stop()
            self.dump()
            QtWidgets.QApplication.quit()
        self.update()

    def dump(self):
        with open(self.log, "w") as f:
            for m in self.lines:
                f.write(json.dumps(m, ensure_ascii=False) + "\n")

    def paintEvent(self, _):
        p = QtGui.QPainter(self)
        p.fillRect(self.rect(), QtGui.QColor(24, 26, 32))
        p.setFont(self.font_)
        now = time.time()
        for m in self.lines:
            y = m["y0"] - m["speed"] * (now - m["t_appear"])
            if y < -LINE_H:
                continue
            r = QtCore.QRectF(m["x"], y, W - 16, LINE_H)
            p.setPen(QtGui.QColor(110, 190, 255))
            name = m["name"] + ": "
            p.drawText(r, QtCore.Qt.AlignmentFlag.AlignVCenter, name)
            off = p.fontMetrics().horizontalAdvance(name)
            p.setPen(QtGui.QColor(235, 235, 235))
            p.drawText(r.adjusted(off, 0, 0, 0), QtCore.Qt.AlignmentFlag.AlignVCenter, m["text"])
        p.end()


def selfcheck():
    rng = random.Random(0)
    gt = json.load(open("gaming_test.json"))
    msgs = [make_message(rng, gt) for _ in range(400)]
    assert {l for _, _, l in msgs} == set(LABELS)
    assert msgs == [make_message(r, gt) for r in [random.Random(0)] for _ in range(400)]  # fixed seed -> reproducible
    print("mock_chat selfcheck ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rate", type=float, default=1.0, help="messages/second")
    ap.add_argument("--duration", type=float, default=30)
    ap.add_argument("--log", default="mock_chat_gt.jsonl")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--selfcheck", action="store_true")
    a = ap.parse_args()
    if a.selfcheck:
        selfcheck()
        sys.exit()
    app = QtWidgets.QApplication([])
    w = ChatWindow(a.rate, a.duration, a.log, a.seed)
    w.show()
    w.start()
    app.exec()
