"""Recorded runs: saving them, listing them, and labelling them for training.

A run has no answer key, so labels come from motion.  Every real note crosses the
lane at constant speed: sightings that agree on one arrival time and move at that
speed are a note, and its position is then known in *every* frame, including those
where the detector missed it.  The key log says when a note was hit and vanished.
Whatever stays unclear is left out of training instead of being guessed.
"""
from __future__ import annotations

from pathlib import Path
from zipfile import BadZipFile

import cv2
import numpy as np

from .geometry import STRIP_LEN, STRIP_WID, T_CENTERS, T_MAX, T_MIN

RUNS = Path(__file__).resolve().parent.parent / "recordings" / "live"
MIN_SECONDS = 10  # shorter runs are not worth training on
ENOUGH = 60  # seconds of usable runs needed before training makes sense
HELD_OUT = 0.25  # the last part of every run is only ever used for testing
TAP, HEAD, TAIL = 0, 1, 2
MAX_PTS = 24


def pack(strips):
    """Four lane strips -> one lossless PNG."""
    return cv2.imencode(".png", strips.transpose(1, 0, 2, 3).reshape(STRIP_LEN, 4 * STRIP_WID, 3),
                        [cv2.IMWRITE_PNG_COMPRESSION, 1])[1].ravel()


def unpack(png):
    return cv2.imdecode(png, cv2.IMREAD_COLOR).reshape(STRIP_LEN, 4, STRIP_WID, 3).transpose(1, 0, 2, 3)


def seconds(path):
    """Length of the trainable part of a run; 0 for runs saved before training existed."""
    try:
        with np.load(path) as z:
            if "strip_ts" not in z.files or len(z["strip_ts"]) < 2:
                return 0.0
            return float(z["strip_ts"][-1] - z["strip_ts"][0]) / 1000
    except (OSError, ValueError, EOFError, BadZipFile):
        return 0.0


def _notes(ts, dets, lane, P):
    """Group one lane's sightings by arrival time -> (clear notes, unclear arrival times)."""
    rows = [(ts[i] + (1 - t) * P, ts[i], t, k) for i, d in enumerate(dets) for k, t, _ in d[lane] if t < 1.02]
    if not rows:
        return [], []
    r = np.array(sorted(rows))
    good, bad = [], []
    for c in np.split(r, np.nonzero(np.diff(r[:, 0]) > 15)[0] + 1):
        early = c[c[:, 2] < 0.95]
        if len(early) == 0:
            continue  # flicker on top of the buttons
        kind = int(np.bincount(c[:, 3].astype(int), minlength=3).argmax())
        a = float(np.median(early[:, 0]))
        x, y = early[:, 1] - early[:, 1].mean(), early[:, 2] - early[:, 2].mean()
        speed = (x * y).sum() / max((x * x).sum(), 1e-9) * P  # 1 = moves like a note
        clear = (len(early) >= 6 and np.ptp(early[:, 2]) > 0.25 and 0.93 < speed < 1.07
                 and (c[:, 3] == kind).mean() > 0.75 and np.abs(early[:, 0] - a).mean() < 8)
        good.append([a, kind]) if clear else bad.append(a)
    # Two "notes" almost on top of each other are one note read two ways.
    twin = {j for i in range(len(good) - 1) if good[i + 1][0] - good[i][0] < 60 for j in (i, i + 1)}
    bad += [good[j][0] for j in twin]
    return [g for j, g in enumerate(good) if j not in twin], bad


def label(ts, dets, P, log, latency):
    """Label every lane of every frame.

    dets: per frame, per lane [(kind, t, score)].  log rows: (sent, planned, lane, is_down).
    Returns usable (frames, 4) bool, points (frames, 4, MAX_PTS, 2) [kind, t], body (frames, 4, STRIP_LEN).
    """
    ts, n = np.asarray(ts, float), len(ts)
    ok = np.ones((n, 4), bool)
    pts = np.full((n, 4, MAX_PTS, 2), -1, np.float32)
    body = np.zeros((n, 4, STRIP_LEN), np.uint8)
    log = np.asarray(log, float).reshape(-1, 4)
    seen = (1 - T_MIN) * P  # how long before arrival a note enters the strip
    for lane in range(4):
        notes, unclear = _notes(ts, dets, lane, P)
        drop = lambda a, b: ok[:, lane].__setitem__((ts > a) & (ts < b), False)
        for a in unclear:
            drop(a - seen - 30, a + 0.16 * P)
        gone, struck = [], []  # when each note left the screen, and whether the bot hit it
        for a, kind in notes:
            e = log[(log[:, 2] == lane) & (log[:, 3] == (kind != TAIL)), 0] + latency
            hit = e[np.abs(e - a) < 80] if len(e) else e
            if len(hit):
                end = float(hit[np.abs(hit - a).argmin()])
                drop(end - 12, end + 12)
            else:  # not hit by the bot: it may slide past the button or be hit by someone else
                end = a - 0.08 * P
                drop(end, a + 0.16 * P)
            gone.append(end)
            struck.append(len(hit) > 0)
        used = [0] * n

        def put(kind, a, end):
            for i in np.nonzero((ts > a - seen) & (ts < end))[0]:
                t = 1 - (a - ts[i]) / P
                if T_MIN < t < T_MAX and used[i] < MAX_PTS:
                    pts[i, lane, used[i]] = kind, t
                    used[i] += 1

        for j, (a, kind) in enumerate(notes):
            put(kind, a, gone[j])
            if kind == HEAD:
                if j + 1 < len(notes) and notes[j + 1][1] == TAIL:
                    b, end = notes[j + 1][0], gone[j + 1]
                    if not struck[j]:  # a missed hold looks different from here on
                        drop(gone[j], b + 0.16 * P)
                    for i in np.nonzero((ts > a - seen) & (ts < end))[0]:
                        lo, hi = 1 - (b - ts[i]) / P, 1 - (a - ts[i]) / P
                        body[i, lane] |= (T_CENTERS > lo) & (T_CENTERS < min(hi, 1.0) if ts[i] >= gone[j] else T_CENTERS < hi)
                else:  # its end was never seen clearly
                    drop(a - seen - 30, notes[j + 1][0] if j + 1 < len(notes) else ts[-1] + 1)
            elif kind == TAIL and (j == 0 or notes[j - 1][1] != HEAD):
                drop(-1e18 if j == 0 else notes[j - 1][0], a + 0.16 * P)
        # A sighting that no label explains means something here is not understood.
        for i, d in enumerate(dets):
            mine = pts[i, lane, :used[i], 1]
            for k, t, score in d[lane]:
                flicker = t > 0.96 and k == TAIL and score < 0.6
                if not flicker and 0.24 < t < 1.12 and (len(mine) == 0 or np.abs(mine - t).min() > 0.03):
                    ok[i, lane] = False
    return ok, pts, body


def trusted(dets, ok, pts):
    """Did the detector see this run well enough to label it?

    A note it never saw at all would be labelled "nothing here".  That cannot be noticed
    directly, but it only happens when the notes it did follow were also often missed.
    """
    seen = total = 0
    for i, lane in zip(*np.nonzero(ok)):
        for k, t in pts[i, lane]:
            if k >= 0 and 0.3 < t < 0.95:
                total += 1
                seen += any(abs(t - q) < 0.03 for _, q, _ in dets[i][lane])
    return total >= 200 and seen >= 0.85 * total


def load(path, detector):
    """(training part, test part) of a run, each (strips, points, body) per usable lane image.

    None if the detector did not see the run clearly enough for its labels to be trusted.
    """
    with np.load(path) as z:
        ts, travel, lat = z["strip_ts"], z["strip_travel"], z["strip_latency"]
        o = np.r_[0, np.cumsum(z["strip_size"])]
        png, log = z["strip_png"], z["log"][:0] if z["dry"] else z["log"]  # watch-only runs log keys never pressed
    frames = np.stack([unpack(png[a:b]) for a, b in zip(o[:-1], o[1:])])
    dets = [detector(f)[0] for f in frames]
    ok, pts, body = label(ts, dets, float(np.median(travel[len(travel) // 5:])), log, float(np.median(lat)))
    if not trusted(dets, ok, pts):
        return None
    cut = ts[0] + (ts[-1] - ts[0]) * (1 - HELD_OUT)
    out = []
    for part in (ts < cut - 1500, ts >= cut):  # the gap keeps any one note out of both parts
        m = ok & part[:, None]
        out.append((frames[m], pts[m], body[m]))
    return out
