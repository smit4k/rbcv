"""Port of the RoBeats judgement engine (notes, windows, ghost taps, scoring).

Frame order matches RobeatsGame:update - advance the clock, process input,
then update notes - including the quirk that taps are judged with the position
from the *previous* frame while holds use the current clock.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

PERFECT, GREAT, OKAY, MISS = "perfect", "great", "okay", "miss"
OKAY_MAX, GREAT_MAX, PERFECT_MAX = 260, 140, 40
PERFECT_MIN, GREAT_MIN, OKAY_MIN = -20, -70, -140
REMOVE_MS = 200
COUNTDOWN_MS = 3000

PRE, HOLDING, HOLD_MISSED, PASSED, REMOVED = range(5)


def judge(delta):
    if not (OKAY_MIN <= delta <= OKAY_MAX):
        return None
    if OKAY_MIN < delta <= GREAT_MIN:
        return OKAY
    if GREAT_MIN < delta <= PERFECT_MIN:
        return GREAT
    if PERFECT_MIN < delta <= PERFECT_MAX:
        return PERFECT
    if PERFECT_MAX < delta <= GREAT_MAX:
        return GREAT
    return OKAY


@dataclass
class Note:
    time: float  # ms, including the countdown
    lane: int
    duration: float = 0.0  # 0 -> tap
    created: float = 0.0
    t: float = 0.0
    state: int = PRE
    body_alpha: float = 1.0

    @property
    def is_hold(self):
        return self.duration > 0

    @property
    def end(self):
        return self.time + self.duration


def load_song(path):
    """Parse a RoBeats Lua song map into [(time_ms, lane, duration_ms)]."""
    text = open(path, encoding="utf8").read()
    out = []
    for m in re.finditer(r"^(note|hold)\(([^)]*)\)", text, re.M):
        a = [float(v) for v in m[2].split(",")]
        out.append((a[0], int(a[1]) - 1, a[2] if m[1] == "hold" else 0.0))
    for m in re.finditer(r"HitObjects \+ 1\] = \{([^}]*)\}", text):  # the other map style
        f = dict(re.findall(r"(\w+)\s*=\s*([\d.]+)", m[1]))
        if "Time" in f:
            out.append((float(f["Time"]), int(f["Track"]) - 1, float(f.get("Duration", 0)) if f["Type"] == "2" else 0.0))
    if not out:
        raise ValueError(f"no notes found in {path}")
    pre = re.search(r"AudioNotePrebufferTime\s*=\s*([\d.]+)", text)
    return sorted(out), float(pre[1]) if pre else 1500.0


class Game:
    def __init__(self, song, prebuffer=1500.0):
        self.song = sorted(song)
        self.prebuffer = prebuffer
        self.now = 0.0
        self.i = 0
        self.notes: list[Note] = []
        self.counts = {PERFECT: 0, GREAT: 0, OKAY: 0, MISS: 0}
        self.chain = self.max_chain = 0
        self.ghosts = 0
        self.errors = []  # (kind, signed ms, + = late)
        self.log = []
        self.effects = []  # (lane, result, time)
        self.pressed = [False] * 4
        self.total = sum(2 if d > 0 else 1 for _, _, d in self.song)
        self.finish = max((s[0] + s[2] for s in self.song), default=0) + COUNTDOWN_MS + 600

    @property
    def finished(self):
        return self.now > self.finish

    def accuracy(self):
        c = self.counts
        return (c[PERFECT] + 0.75 * c[GREAT] + 0.25 * c[OKAY]) / max(1, self.total + c[MISS])

    def _hit(self, res, lane, time_miss=False, kind=""):
        self.effects.append((lane, res, self.now))
        self.log.append((self.now, lane, res, kind))
        if res in (PERFECT, GREAT):
            self.chain += 1
            self.counts[res] += 1
        elif res == OKAY:
            self.counts[OKAY] += 1
        elif self.chain > 0 or time_miss:
            self.chain = 0
            self.counts[MISS] += 1
        self.max_chain = max(self.max_chain, self.chain)

    def _press(self, lane):
        self.pressed[lane] = True
        for n in self.notes:
            if n.lane != lane:
                continue
            if not n.is_hold and n.state == PRE:
                delta = (n.time - n.created) * (1 - n.t)
                res = judge(delta)
                if res:
                    n.state = REMOVED
                    self.errors.append(("tap", -delta))
                    self._hit(res, lane, kind="tap")
                    return
            elif n.is_hold and n.state in (PRE, HOLD_MISSED):
                delta = self.now - (n.time if n.state == PRE else n.end)
                res = judge(delta)
                if res:
                    self.errors.append(("head" if n.state == PRE else "tail", delta))
                    n.state = HOLDING if n.state == PRE else PASSED
                    self._hit(res, lane, kind="head")
                    return
        self.ghosts += 1
        self._hit(MISS, lane, kind="ghost")

    def _release(self, lane):
        self.pressed[lane] = False
        for n in self.notes:
            if n.lane != lane or not n.is_hold or n.state not in (HOLDING, HOLD_MISSED):
                continue
            delta = self.now - n.end
            res = judge(delta)
            if res:
                self.errors.append(("tail", delta))
                n.state = PASSED
                self._hit(res, lane, kind="tail")
                return
            if n.state == HOLDING:
                n.state = HOLD_MISSED
                self._hit(MISS, lane, kind="early release")
                return

    def update(self, dt_ms, events=()):
        """Advance one frame.  ``events``: ordered (lane, is_down) since last frame."""
        self.now += dt_ms
        while self.i < len(self.song) and self.now + self.prebuffer - COUNTDOWN_MS >= self.song[self.i][0]:
            time, lane, dur = self.song[self.i]
            self.notes.append(Note(time + COUNTDOWN_MS, lane, dur, created=self.now))
            self.i += 1
        # The engine polls just-pressed / just-released flags once per frame.
        for lane in range(4):
            ev = [d for l, d in events if l == lane]
            if True in ev:
                self._press(lane)
            if False in ev:
                self._release(lane)
        keep = []
        for n in self.notes:
            n.t = (self.now - n.created) / (n.time - n.created)
            if not n.is_hold:
                if n.state == PRE and self.now > n.time + REMOVE_MS:
                    self._hit(MISS, n.lane, True, "tap missed")
                    n.state = REMOVED
            else:
                if n.state == PRE and self.now > n.time + REMOVE_MS:
                    self._hit(MISS, n.lane, True, "head missed")
                    n.state = HOLD_MISSED
                elif n.state != PRE and self.now > n.end + REMOVE_MS:
                    if n.state in (HOLDING, HOLD_MISSED):
                        self._hit(MISS, n.lane, True, "tail missed")
                    n.state = REMOVED
                tgt = 0.1 if n.state == HOLD_MISSED else 1.0
                n.body_alpha += (tgt - n.body_alpha) * min(1.0, dt_ms / 100)
            if n.state != REMOVED:
                keep.append(n)
        self.notes = keep
        self.effects = [e for e in self.effects if self.now - e[2] < 700]

    def tail_t(self, n):
        return (self.now - n.end + self.prebuffer) / self.prebuffer
