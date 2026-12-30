"""Randomised synthetic training strips with exact labels."""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from . import engine as E
from .geometry import BIN_T, STRIP_LEN, STRIP_WID, T_CENTERS, T_MAX, T_MIN, Camera, roi, strip_maps
from .render import RESULT_BGR, Drawable, Style, draw_caps, draw_effect, draw_note, draw_scene, live_style

KINDS = 3  # tap, hold head, hold tail
MAX_PTS = 24


def _col(rng, lo=0, hi=255):
    return tuple(float(v) for v in rng.integers(lo, hi + 1, 3))


def _vivid(rng):
    hsv = np.uint8([[[rng.integers(0, 180), rng.integers(0, 256) if rng.random() < 0.3 else rng.integers(120, 256),
                      rng.integers(140, 256)]]])
    return tuple(float(v) for v in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])


def minimalist_style(rng):
    """RoBeats' "Minimalist (Dark Mode)" stage, with colours varied around the real ones."""
    s = live_style()
    near = lambda c, k=14: tuple(float(np.clip(v + rng.normal(0, k), 0, 255)) for v in c)
    s.background = tuple(float(v) for v in rng.integers(0, 6, 3))
    s.lane_tracks = [near(c, 8) for c in s.lane_tracks]
    s.button, s.glow = near(s.button), _col(rng, 235) if rng.random() < 0.7 else _col(rng, 150)
    s.tail_alpha = rng.uniform(0.5, 1.0)
    s.lane_buttons = [near(c) for c in s.lane_buttons]
    s.outline = near(s.outline, 10)
    s.side = 1.0 if rng.random() < 0.6 else rng.uniform(0.7, 1.0)
    s.base_side, s.base_alpha = rng.uniform(0.75, 1.0), rng.uniform(0.7, 1.0)
    s.hold_alpha = rng.uniform(0.15, 1.0)
    if rng.random() < 0.6:
        s.lane_notes = [near(c) for c in s.lane_notes]
    else:  # "Note Color" is a user setting
        c, d = _vivid(rng), _vivid(rng)
        s.lane_notes = [c, d, c, d] if rng.random() < 0.5 else [_vivid(rng) for _ in range(4)]
        if rng.random() < 0.5:
            s.lane_buttons = [_mul_col(v, 0.85) for v in s.lane_notes]
    return s


def _mul_col(c, k):
    return tuple(float(v * k) for v in c)


def random_style(rng, h, w):
    if rng.random() < 0.6:
        return minimalist_style(rng)
    s = Style()
    if rng.random() < 0.65:
        s.note = _vivid(rng)
        s.hold = s.note if rng.random() < 0.6 else _vivid(rng)
        s.outline = tuple(v * rng.uniform(0.05, 0.5) for v in s.note) if rng.random() < 0.7 else _col(rng, 0, 90)
        if rng.random() < 0.3:
            s.lane_notes = [_vivid(rng) for _ in range(4)]
    s.side = rng.uniform(0.55, 1.0)
    s.track, s.track_alpha = _col(rng, 60), rng.uniform(0, 0.7)
    s.button, s.button_ring, s.glow = _col(rng), _col(rng), _col(rng, 150)
    s.hold_alpha = 1.0 if rng.random() < 0.5 else rng.uniform(0.2, 1.0)
    s.base_alpha, s.tail_alpha = rng.uniform(0.4, 1.0), rng.uniform(0.5, 1.0)
    s.tail_plate, s.hold_outline = rng.random() < 0.3, rng.random() < 0.4
    s.floor = None if rng.random() < 0.25 else _col(rng, 0, 170)
    mode = rng.random()
    if mode < 0.3:
        s.background = _col(rng, 0, 200)
    else:
        k = int(rng.integers(2, 14))
        small = rng.integers(0, int(rng.integers(40, 256)), (k, k + 2, 3)).astype(np.uint8)
        interp = cv2.INTER_NEAREST if rng.random() < 0.15 else cv2.INTER_CUBIC
        s.background = cv2.resize(small, (w, h), interpolation=interp)
    return s


def random_layout(rng):
    """Notes on each lane in t-space, including mid-hold and missed states."""
    out = []
    dens = rng.choice([0.05, 0.09, 0.16, 0.35])
    for lane in range(4):
        if rng.random() < 0.08:
            continue
        t = rng.uniform(0.86, 1.13)
        if rng.random() < 0.4:  # a hold in progress
            tail = rng.uniform(-0.5, 1.02)
            if rng.random() < 0.8:
                out.append(Drawable(lane, 1.0 + rng.uniform(0, 1), tail, head=False, tail=tail >= 0))
            else:
                out.append(Drawable(lane, 1.0 + rng.uniform(0, 0.3), tail, head=False, tail=tail >= 0,
                                    alpha=rng.uniform(0.05, 0.8), outline=False))
            t = tail - rng.uniform(0.035, 0.05 + dens)
        while t > 0:
            if rng.random() < 0.3:
                dur = rng.uniform(0.05, 0.12) if rng.random() < 0.4 else rng.uniform(0.1, 0.9)
                out.append(Drawable(lane, t, t - dur, tail=t - dur >= 0))
                t -= dur
            else:
                out.append(Drawable(lane, t))
            t -= rng.uniform(0.042, 0.05 + 2 * dens)
    out.sort(key=lambda d: d.t if d.tail_t is None else d.tail_t)
    return out


def make_frame(rng):
    h = int(rng.choice([720, 900, 1080, 1080, 1080, 1440]))
    w = int(h * rng.choice([16 / 9, 16 / 9, 16 / 10, 4 / 3]))
    true = Camera(w, h)
    if rng.random() < 0.6:  # other viewpoints
        d, u, l = rng.uniform(35, 42), rng.uniform(11, 21), rng.uniform(13, 22)
        true = Camera(w, h, rng.uniform(62, 78), (-d, u, d), (-l, 0, l))
    l0, t0, r0, b0 = roi(true, pad=12)
    cam = Camera(w, h, true.fov, true.pos, true.look, (-l0, -t0))
    img = np.empty((b0 - t0, r0 - l0, 3), np.uint8)
    style = random_style(rng, *img.shape[:2])
    pressed = rng.random(4) * (rng.random(4) < 0.4)
    draw_scene(img, cam, style, pressed)
    for _ in range(rng.integers(0, 7) if style.lane_tracks is None else 0):  # scenery clutter behind the notes
        c = (int(rng.integers(0, img.shape[1])), int(rng.integers(0, img.shape[0])))
        if rng.random() < 0.5:
            cv2.circle(img, c, int(rng.integers(3, 60)), _col(rng), -1 if rng.random() < 0.5 else 2, cv2.LINE_AA)
        else:
            q = (int(rng.integers(0, img.shape[1])), int(rng.integers(0, img.shape[0])))
            cv2.line(img, c, q, _col(rng), int(rng.integers(1, 9)), cv2.LINE_AA)
    notes = random_layout(rng)
    for d in notes:
        draw_note(img, cam, d, style)
    draw_caps(img, cam, style, pressed)
    for lane in range(4):
        for _ in range(rng.integers(0, 3)):
            res = rng.choice(list(RESULT_BGR))
            u = rng.random()
            col = RESULT_BGR[res] if u < 0.5 else (float(rng.integers(60, 230)),) * 3 if u < 0.75 else _vivid(rng)
            draw_effect(img, cam, lane, col, rng.random(), rng.random() < 0.6,
                        res.upper() if rng.random() < 0.6 else None,
                        (rng.uniform(-2, 2), rng.uniform(-1.5, 2.5)), rng.uniform(0.9, 2.2))
    # sampling misalignment = calibration error the detector must tolerate
    j = rng.normal(0, 1.0, 2) * h / 1080
    mx, my = strip_maps(Camera(w, h, true.fov, true.pos, true.look, (-l0 + j[0], -t0 + j[1])))
    s = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if rng.random() < 0.3:
        s = cv2.GaussianBlur(s, (3, 3), rng.uniform(0.3, 0.9))
    f = s.astype(np.float32) * rng.uniform(0.65, 1.25) + rng.uniform(-18, 18)
    f += rng.normal(0, rng.uniform(0, 5), f.shape)
    s = np.clip(f, 0, 255).astype(np.uint8).reshape(4, STRIP_LEN, STRIP_WID, 3)

    pts = np.full((4, MAX_PTS, 2), -1, np.float32)  # kind, t
    body = np.zeros((4, STRIP_LEN), np.uint8)
    n = [0] * 4

    def add(lane, kind, t):
        if T_MIN < t < T_MAX and n[lane] < MAX_PTS:
            pts[lane, n[lane]] = kind, t
            n[lane] += 1

    for d in notes:
        if d.tail_t is None:
            add(d.lane, 0, d.t)
            continue
        if d.head:
            add(d.lane, 1, d.t)
        if d.tail:
            add(d.lane, 2, d.tail_t)
        if d.alpha > 0.5:
            end = d.t if d.head else min(d.t, 1.0)
            body[d.lane] |= (T_CENTERS > d.tail_t) & (T_CENTERS < end)
    return s, pts, body


def _chunk(a):
    seed, n = a
    cv2.setNumThreads(1)
    rng = np.random.default_rng(seed)
    out = [make_frame(rng) for _ in range(n)]
    return tuple(np.concatenate(x) for x in zip(*out))


def generate(frames, seed=0, workers=None, chunk=250):
    workers = workers or max(1, (os.cpu_count() or 4) - 2)
    jobs = [((seed, i), min(chunk, frames - i)) for i in range(0, frames, chunk)]
    if workers == 1 or len(jobs) == 1:
        parts = [_chunk(j) for j in jobs]
    else:
        with ProcessPoolExecutor(workers) as ex:
            parts = list(ex.map(_chunk, jobs))
    return tuple(np.concatenate(x) for x in zip(*parts))
