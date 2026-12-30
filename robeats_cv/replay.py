"""Check the detector and tracker against a real recording (no key presses).

Every real note moves at constant speed, so a note seen in many frames must fall
on a straight line.  Gaps in that line are missed detections and the scatter
around it is the position error, which gives real-footage metrics without labels.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from .detector import Detector
from .geometry import STRIP_LEN, STRIP_WID, Camera, strip_maps
from .player import Config, Player


def detections(video, det, limit=None):
    ts = np.load(Path(video).with_suffix(".npy"))
    cap = cv2.VideoCapture(str(video))
    maps, out, n = None, [], 0
    while n < len(ts) and (limit is None or n < limit):
        ok, f = cap.read()
        if not ok:
            break
        if maps is None:
            maps = strip_maps(Camera(f.shape[1], f.shape[0]))
        s = cv2.remap(f, *maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        out.append((ts[n], *det(s.reshape(4, STRIP_LEN, STRIP_WID, 3))))
        n += 1
    return out


def analyse(dets):
    """Follow every note through the recording; returns per-note summaries."""
    p = Player(Config(adapt=False))
    seen = {}
    for ts, d, body in dets:
        p.on_frame(ts, d, body)
        for lane in p.tracks:
            for tr in lane:
                seen[id(tr)] = tr
    times = np.array([d[0] for d in dets])
    rows = []
    for tr in seen.values():
        a, t = np.array(tr.ts), np.array(tr.t)
        if len(a) < 3:
            rows.append(dict(lane=tr.lane, n=len(a), stray=True, t0=t[0], ts=a[0], kind=tr.kind))
            continue
        ok = t < 0.97
        k, c = np.polyfit(a[ok] - a[0], t[ok], 1) if ok.sum() > 5 else (np.nan, 0)
        res = (t[ok] - (k * (a[ok] - a[0]) + c)) / k if ok.sum() > 5 else np.array([np.nan])
        total = ((times >= a[0]) & (times <= a[-1])).sum()
        rows.append(dict(lane=tr.lane, n=len(a), stray=t[-1] - t[0] < 0.3, t0=t[0], t1=t[-1], ts=a[0], kind=tr.kind,
                         travel=1 / k, rms=float(res.std()), worst=float(np.abs(res).max()), cover=len(a) / total,
                         hit=tr.estimate(p.P)))
    return rows, p.P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    a = ap.parse_args()
    rows, P = analyse(detections(a.video, Detector()))
    good = [r for r in rows if not r["stray"]]
    print(f"{len(good)} notes, {len(rows) - len(good)} stray/partial tracks, travel time {P:.0f} ms")
    print(f"frames in which each note was found: mean {np.mean([r['cover'] for r in good]):.2%}, "
          f"worst note {min(r['cover'] for r in good):.2%}")
    print(f"position scatter: median {np.median([r['rms'] for r in good]):.2f} ms, "
          f"worst note {max(r['rms'] for r in good):.2f} ms")
    print(f"travel time per note: {np.min([r['travel'] for r in good]):.0f}-{np.max([r['travel'] for r in good]):.0f} ms")
    print("kinds:", {k: sum(r["kind"] == i for r in good) for i, k in enumerate(("tap", "head", "tail"))})
    for r in rows:
        if r["stray"]:
            print("  stray", {k: (round(float(v), 2) if not isinstance(v, bool) else v) for k, v in r.items()})


if __name__ == "__main__":
    main()
