"""Closed-loop benchmark: rendered frames in, key events out, engine judging."""
from __future__ import annotations

import argparse
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from . import engine as E
from .geometry import STRIP_LEN, STRIP_WID, Camera, strip_maps
from .player import Config, Player
from .render import GameRenderer, Style, live_style

SONGS = Path(__file__).resolve().parent.parent / "songs"


def random_song(rng, seconds=60, nps=8.0, hold_ratio=0.15, min_gap=90, jacks=0.15):
    """Streams, chords, jacks and holds, with a minimum per-lane gap."""
    out, free, t = [], [0.0] * 4, 0.0
    while t < seconds * 1000:
        k = int(rng.choice([1, 2, 3, 4], p=[0.68, 0.24, 0.06, 0.02]))
        lanes = [l for l in rng.permutation(4) if free[l] <= t]
        for lane in lanes[:k]:
            dur = 0.0
            if rng.random() < hold_ratio:
                dur = float(rng.uniform(120, 1400))
            out.append((t, int(lane), dur))
            free[lane] = t + dur + min_gap
        step = 1000 / nps * 1.4 * rng.choice([0.5, 1, 1, 2], p=[0.2, 0.4, 0.3, 0.1])
        t += step
    return sorted(out)


def run(detector, song, prebuffer=1500.0, fps=60.0, jitter=0.08, drop=0.004, input_ms=(2, 6),
        capture_ms=(4, 9), stamp_noise=0.4, style=None, cam=None, cfg=None, seed=0, view=None):
    """Simulate one song.  Latencies are (min, max) ms; ``drop`` = lost captures."""
    rng = np.random.default_rng(seed)
    cam = cam or Camera()
    game, ren = E.Game(song, prebuffer), GameRenderer(cam, style or live_style())
    mx, my = strip_maps(cam)
    player = Player(cfg)
    wall, frame = 0.0, 1000 / fps
    pending = []  # processed detections waiting for the pipeline: (ready, ts, dets, body)
    sent = []  # key events: (arrives, lane, down)
    ms = []
    while not game.finished:
        dt = frame * max(0.3, 1 + rng.normal(0, jitter)) + (frame if rng.random() < 0.003 else 0)
        end = wall + dt
        # Bot side: between two game frames, handle ready frames and due actions in order.
        now = wall
        while True:
            act = player.next_action()
            ta = max(act[0], now) if act else 1e18
            tp = max(pending[0][0], now) if pending else 1e18
            if min(ta, tp) >= end:
                break
            if tp <= ta:
                now = tp
                _, ts, dets, body = pending.pop(0)
                player.on_frame(ts, dets, body)
            else:
                now = ta
                player.commit(act, now)
                sent.append((now + rng.uniform(*input_ms), act[1], act[2]))
        wall = end
        ev = [(l, d) for a, l, d in sent if a <= wall]
        sent = [s for s in sent if s[0] > wall]
        game.update(dt, ev)
        if rng.random() < drop:
            continue
        img = ren.render(game)
        t0 = time.perf_counter()
        strips = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        dets, body = detector(strips.reshape(4, STRIP_LEN, STRIP_WID, 3))
        ms.append((time.perf_counter() - t0) * 1000)
        pending.append((wall + rng.uniform(*capture_ms), wall + rng.normal(0, stamp_noise), dets, body))
        if view:
            view(img, game)
    err = np.array([e for _, e in game.errors]) if game.errors else np.zeros(1)
    centred = np.array([e + 10 if k == "tap" else e - 10 for k, e in game.errors] or [0.0])
    return dict(accuracy=game.accuracy() * 100, **game.counts, ghosts=game.ghosts, total=game.total,
                max_chain=game.max_chain, aim_bias=float(centred.mean()), aim_std=float(centred.std()),
                worst=float(np.abs(centred).max()), travel=player.P, latency=player.latency,
                infer_ms=float(np.median(ms)), infer_p99=float(np.percentile(ms, 99)),
                bad=[l for l in game.log if l[2] != E.PERFECT][:12])


def fmt(name, r):
    c = "FULL COMBO" if r[E.MISS] == 0 and r[E.OKAY] == 0 else "MISSED"
    return (f"{name:<34} acc {r['accuracy']:6.2f}%  P {r[E.PERFECT]:4d} G {r[E.GREAT]:3d} O {r[E.OKAY]:2d} "
            f"M {r[E.MISS]:2d}  aim {r['aim_bias']:+5.1f}±{r['aim_std']:4.1f} worst {r['worst']:4.1f} ms  "
            f"infer {r['infer_ms']:.1f}/{r['infer_p99']:.1f} ms  {c}")


def suite_cases(quick=False):
    """The benchmark songs as [(name, arguments for run)]; always the same ones."""
    from .data import random_style
    rng = np.random.default_rng(5)
    cases = []
    for f in sorted(SONGS.glob("*.lua")):
        song, pre = E.load_song(f)
        song = [n for n in song if n[0] < 30000] if quick else song
        cases += [(f"{f.stem} @{fps}fps", dict(song=song, prebuffer=pre, fps=fps)) for fps in (60, 165)]
    sec = 20 if quick else 60
    for nps, pre, fps in ((6, 1500, 60), (10, 1000, 60), (14, 750, 60), (14, 750, 165), (18, 600, 165), (22, 500, 240)):
        s = random_song(np.random.default_rng(nps), sec, nps, min_gap=80 if nps > 12 else 110)
        cases.append((f"random {nps}nps travel{pre} @{fps}fps", dict(song=s, prebuffer=pre, fps=fps)))
    for i in range(2 if quick else 6):
        s = random_song(np.random.default_rng(100 + i), sec, 10)
        cases.append((f"random style {i} @{60 if i % 2 else 144}fps",
                      dict(song=s, prebuffer=900, fps=60 if i % 2 else 144, style=random_style(rng, 1080, 1920), seed=i)))
    return cases


def suite(detector, quick=False):
    out = []
    for name, kw in suite_cases(quick):
        r = run(detector, **kw)
        out.append((name, r))
        print(fmt(name, r), flush=True)
        for b in r["bad"][:4]:
            print("      ", b)
    n = Counter()
    for _, r in out:
        for k in (E.PERFECT, E.GREAT, E.OKAY, E.MISS, "total"):
            n[k] += r[k]
    fc = sum(r[E.MISS] == 0 and r[E.OKAY] == 0 for _, r in out)
    print(f"\n{fc}/{len(out)} full combos, {n['total']} judgements: {dict(n)}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    from .detector import Detector
    suite(Detector(), a.quick)


if __name__ == "__main__":
    main()
