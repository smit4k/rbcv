"""Turns per-frame detections into precisely timed key events.

Clock: milliseconds on the capture timestamp clock.  A note with progress ``t``
in a frame stamped ``ts`` arrives at ``ts + (1 - t) * P`` where P is the note
travel time, so every sighting is an independent estimate of the same arrival.

Judging: the engine marks taps Perfect from 40 ms early to 20 ms late, but holds
from 20 ms early to 40 ms late, so taps aim 10 ms early and holds 10 ms late.

Latency: a judged note disappears in the very frame that judged it.  Comparing
that frame's timestamp with the moment the key was sent measures the whole
input -> game -> display -> capture loop, which is tracked continuously.
"""
from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass, field

import numpy as np

TAP, HEAD, TAIL = 0, 1, 2
TAP_AIM, HOLD_AIM = -10.0, 10.0


@dataclass
class Config:
    travel_ms: float = 1500.0  # initial guess; measured from the notes
    latency_ms: float = 25.0  # initial guess; measured from the hits
    tap_hold_ms: float = 34.0
    min_up_ms: float = 24.0
    gate_ms: float = 38.0
    min_obs: int = 4
    spawn_max_t: float = 0.86  # nothing new may appear on top of the buttons
    adapt: bool = True
    offset_ms: float = 0.0  # + presses later; corrects a consistent early/late bias
    variance_ms: float = 0.0  # each hit lands up to this much early or late, at random


@dataclass
class Track:
    lane: int
    ts: list = field(default_factory=list)
    t: list = field(default_factory=list)
    votes: np.ndarray = field(default_factory=lambda: np.zeros(3))
    fired: float | None = None  # when its key event was sent
    settled: bool = False  # latency sample taken / no longer interesting
    arrival: float = 0.0
    score: float = 0.0  # confidence of the latest sighting
    id: int = 0  # counts up from 1, for the overlay
    # Share of variance_ms, mostly near 0.  Drawn once: plans are recomputed all the time.
    dev: float = field(default_factory=lambda: random.triangular(-1, 1))

    @property
    def kind(self):
        return int(self.votes.argmax())

    def add(self, ts, t, kind, score):
        self.ts.append(ts)
        self.t.append(t)
        self.votes[kind] += score
        self.score = float(score)

    def recent(self, P):
        a = np.asarray(self.ts[-3:]) + (1 - np.asarray(self.t[-3:])) * P
        return float(a.mean())

    def estimate(self, P):
        ts, t = np.asarray(self.ts[-60:]), np.asarray(self.t[-60:])
        left = (1 - t) * P
        w = 1 / (2.0 ** 2 + (0.012 * left) ** 2)
        a = ts + left
        m = (a * w).sum() / w.sum()
        ok = np.abs(a - m) < 25
        if ok.sum() >= 3:
            m = (a[ok] * w[ok]).sum() / w[ok].sum()
        self.arrival = float(m)
        return self.arrival

    def moving(self, P):
        """False for things that sit still, such as an overlay covering the lanes."""
        return self.t[-1] - self.t[0] > 0.4 * (self.ts[-1] - self.ts[0]) / P

    def travel(self):
        """(P estimate, weight) from this note's own motion."""
        if len(self.ts) < 8 or self.t[-1] - self.t[0] < 0.15:
            return None
        ts, t = np.asarray(self.ts), np.asarray(self.t)
        x = ts - ts.mean()
        k = (x * (t - t.mean())).sum() / (x * x).sum()
        return (1 / k, float((x * x).sum())) if k > 1e-5 else None


class Player:
    def __init__(self, cfg: Config | None = None):
        self.cfg = cfg or Config()
        self.P = self.cfg.travel_ms
        self.latency = self.cfg.latency_ms
        self.tracks: list[list[Track]] = [[] for _ in range(4)]
        self.travels = deque(maxlen=24)
        self.lat_samples = deque(maxlen=41)
        self.frames = deque(maxlen=60)
        self.last_ts = None
        self.locked = False
        self.down = [False] * 4
        self.holding: list[Track | None] = [None] * 4
        self.down_at = [-1e9] * 4
        self.up_at = [-1e9] * 4
        self.no_body = [0] * 4
        self.last_seen = None
        self.last_id = 0
        self.stats = dict(presses=0, dropped=0, travel=self.P)

    # -- perception -------------------------------------------------------
    @property
    def frame_ms(self):
        return float(np.median(self.frames)) if len(self.frames) >= 5 else 16.7

    def _update_travel(self):
        live = [tr.travel() for lane in self.tracks for tr in lane if not tr.fired]
        cand = [c for c in live if c and 200 < c[0] < 6000] + list(self.travels)
        if not cand:
            return
        cand.sort()
        w = np.cumsum([c[1] for c in cand])
        self.P = cand[int(np.searchsorted(w, w[-1] / 2))][0]
        self.locked = True
        self.stats["travel"] = self.P

    def on_frame(self, ts, dets, body=None):
        """``dets``: per lane [(kind, t, score)] for the frame presented at ``ts``."""
        if self.last_ts is not None:
            if ts <= self.last_ts:
                return
            if ts - self.last_ts < 100:
                self.frames.append(ts - self.last_ts)
        dt = 0 if self.last_ts is None else ts - self.last_ts
        self.last_ts = ts
        if any(dets):
            if self.last_seen is not None and ts - self.last_seen > 4000:
                self.travels.clear()  # new song: note speed may have changed
                self.locked = False
            self.last_seen = ts

        for lane in range(4):
            self._match(lane, ts, dt, dets[lane])
        self._update_travel()
        for lane in range(4):
            keep = []
            for tr in self.tracks[lane]:
                tr.estimate(self.P)
                stale = ts - tr.ts[-1]
                if tr.fired is None and (stale > 250 or tr.arrival < ts - 180 or (len(tr.ts) < 3 and stale > 60)):
                    self.stats["dropped"] += len(tr.ts) >= self.cfg.min_obs
                    continue
                if tr.fired is not None and ts > max(tr.arrival, tr.fired) + 260:
                    continue
                keep.append(tr)
            keep.sort(key=lambda q: q.arrival)
            self.tracks[lane] = keep
            if body is not None:
                self._check_body(lane, ts, body[lane])

    def _match(self, lane, ts, dt, dets):
        P, tracks = self.P, self.tracks[lane]
        pairs = []
        for j, tr in enumerate(tracks):
            for i, (kind, t, score) in enumerate(dets):
                if self.locked:
                    d = abs(ts + (1 - t) * P - tr.recent(P))
                    if d < self.cfg.gate_ms:
                        pairs.append((d, j, i))
                else:  # speed unknown: accept any plausible forward motion
                    step = t - tr.t[-1]
                    el = ts - tr.ts[-1]
                    if -0.004 <= step <= el / 250 + 0.004:
                        pairs.append((abs(step - el / P) * P, j, i))
        used_t, used_d = set(), set()
        for d, j, i in sorted(pairs):
            if j in used_t or i in used_d:
                continue
            used_t.add(j)
            used_d.add(i)
            tr, (kind, t, score) = tracks[j], dets[i]
            if tr.fired is None or not tr.settled:
                tr.add(ts, t, kind, score)
        for j, tr in enumerate(tracks):
            if tr.fired is not None and not tr.settled and j not in used_t and ts > tr.fired:
                tr.settled = True
                gap = ts - tr.ts[-1]
                sample = ts - tr.fired
                # Tail ends sit under the button glow; only taps and heads are clean.
                if self.cfg.adapt and tr.kind != TAIL and gap < 1.6 * self.frame_ms and 0 < sample < 150:
                    self.lat_samples.append(sample)
                    if len(self.lat_samples) >= 3:
                        self.latency += 0.25 * (float(np.median(self.lat_samples)) - self.latency)
        for i, (kind, t, score) in enumerate(dets):
            if i not in used_d and t < self.cfg.spawn_max_t:
                a = ts + (1 - t) * P
                if self.locked and any(abs(a - tr.arrival) < 25 for tr in tracks if tr.arrival):
                    continue
                self.last_id += 1
                tr = Track(lane, id=self.last_id)
                tr.add(ts, t, kind, score)
                tr.arrival = a
                tracks.append(tr)

    def _check_body(self, lane, ts, body):
        """A held key with no hold body on screen means a tap was misread."""
        tr = self.holding[lane]
        self.no_body[lane] += 1
        if tr is None or ts < tr.arrival + 60:
            self.no_body[lane] = 0
            return
        i0, i1 = 185, 208  # t = 0.885 .. 0.97
        tail_near = any(q.fired is None and q.arrival - ts < 0.25 * self.P for q in self.tracks[lane])
        if tail_near or body[i0:i1].mean() > 0.3:
            self.no_body[lane] = 0

    # -- action -----------------------------------------------------------
    def _next(self, lane):
        for tr in self.tracks[lane]:
            if tr.fired is None and len(tr.ts) >= self.cfg.min_obs and tr.moving(self.P):
                return tr
        return None

    def _when(self, tr, is_hold_event):
        at = tr.arrival + self.cfg.offset_ms + tr.dev * self.cfg.variance_ms - self.latency
        if is_hold_event:
            return at + HOLD_AIM
        # Taps are judged with the previous frame's position.
        return at + TAP_AIM + self.frame_ms

    def plan(self, lane):
        """Next (time, lane, is_down, track) for a lane, or None."""
        nxt = self._next(lane)
        if self.down[lane]:
            if self.holding[lane] is not None:
                if self.no_body[lane] >= 6:
                    return self.last_ts, lane, False, None
                if nxt is None:
                    return None
                return self._when(nxt, True), lane, False, nxt
            up = self.down_at[lane] + self.cfg.tap_hold_ms
            if nxt is not None:
                press = self._when(nxt, nxt.kind != TAP)
                up = min(up, max(self.down_at[lane] + 12, press - self.cfg.min_up_ms))
            return up, lane, False, None
        if nxt is None:
            return None
        return max(self._when(nxt, nxt.kind != TAP), self.up_at[lane] + 4), lane, True, nxt

    def next_action(self):
        plans = [p for p in (self.plan(i) for i in range(4)) if p]
        return min(plans, key=lambda p: p[0]) if plans else None

    def commit(self, action, now):
        """Record that ``action`` was sent at ``now``."""
        _, lane, is_down, tr = action
        self.down[lane] = is_down
        if tr is not None:
            tr.fired = now
        if is_down:
            self.stats["presses"] += 1
            self.down_at[lane] = now
            self.holding[lane] = tr if tr.kind == HEAD else None
            self.no_body[lane] = 0
        else:
            self.up_at[lane] = now
            self.holding[lane] = None

    def release_all(self):
        lanes = [i for i in range(4) if self.down[i]]
        self.down = [False] * 4
        self.holding = [None] * 4
        return lanes
