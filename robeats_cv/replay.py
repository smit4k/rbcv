"""Check the detector and tracker against a real recording (no key presses).

Every real note moves at constant speed, so a note seen in many frames must fall
on a straight line.  Gaps in that line are missed detections and the scatter
around it is the position error, which gives real-footage metrics without labels.

With --video it instead saves the recording with the debug overlay drawn on it.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from . import overlay as O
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


def _writer(path, size, fps):
    """H.264 from Windows itself; plain MPEG-4 where that is missing."""
    for api, code in ((cv2.CAP_MSMF, "avc1"), (cv2.CAP_FFMPEG, "mp4v")):
        w = cv2.VideoWriter(str(path), api, cv2.VideoWriter_fourcc(*code), fps, size)
        if w.isOpened():
            return w
    raise SystemExit(f"Could not write {path}")


def export(video, det, out, start=0.0, seconds=None, fps=60, warmup=3.0):
    """Save ``video`` with the overlay on it, in real time.  Key presses are the ones the bot would make."""
    out = Path(out)
    if out.suffix.lower() != ".mp4":
        raise SystemExit("The video name must end in .mp4")
    ts = np.load(Path(video).with_suffix(".npy"))
    clock = (ts - ts[0]) / 1000
    first = int(np.searchsorted(clock, max(0, start - warmup)))  # let the tracker settle before the clip begins
    last = clock[-1] if seconds is None else start + seconds
    cap, p, vision = cv2.VideoCapture(str(video)), Player(Config(adapt=False)), []
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    w = maps = None
    written = 0
    for n in range(first, len(ts)):
        ok, f = cap.read()
        if not ok or clock[n] > last:
            break
        if maps is None:
            size = f.shape[1] // 2 * 2, f.shape[0] // 2 * 2  # H.264 needs even sizes
            maps = strip_maps(Camera(f.shape[1], f.shape[0]))
            cam, (l, t, r, b) = O.area((0, 0, f.shape[1], f.shape[0]))
            layer = np.zeros((b - t, r - l, 4), np.uint8)
            w = _writer(out, size, fps)
        t0 = time.perf_counter()
        s = cv2.remap(f, *maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        dets, body = det(s.reshape(4, STRIP_LEN, STRIP_WID, 3))
        vision.append((time.perf_counter() - t0) * 1000)
        p.on_frame(ts[n], dets, body)
        while (act := p.next_action()) and act[0] <= ts[n]:
            p.commit(act, act[0])
        if clock[n] < start + written / fps:
            continue
        m = dict(O.packet(p, dets, body), mode="REPLAY", keys="askl", runtime=det.runtime,
                 vision=float(np.median(vision[-200:])))
        O.draw(layer, cam, (l, t), m, ts[n])
        part = f[t:b, l:r]
        see = cv2.cvtColor(255 - layer[..., 3], cv2.COLOR_GRAY2BGR)
        part[:] = cv2.add(cv2.multiply(part, see, scale=1 / 255), layer[..., :3])
        while clock[n] >= start + written / fps:  # repeats a frame where the recording has a gap
            w.write(f[:size[1], :size[0]])
            written += 1
    if w:
        w.release()
    if not written:
        raise SystemExit("Nothing to save: the recording ends before that point.")
    print(f"Saved {written / fps:.1f} s to {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("recording")
    ap.add_argument("--video", metavar="OUT.mp4", help="save the recording with the debug overlay on it")
    ap.add_argument("--start", type=float, default=0.0, help="seconds into the recording")
    ap.add_argument("--seconds", type=float, help="length of the clip; omitted = to the end")
    a = ap.parse_args()
    if a.video:
        return export(a.recording, Detector(), a.video, a.start, a.seconds)
    rows, P = analyse(detections(a.recording, Detector()))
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
