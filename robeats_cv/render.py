"""Software renderer for RoBeats notes.

Shapes, sizes and animation curves are the engine's (cylinder taps, sphere hold
ends, tube bodies).  Colours, lighting and scenery are a ``Style`` so training
data can randomise them.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from . import engine as E
from .geometry import CENTER, TRACK_END, TRACK_START, Camera, lane_lateral, lane_point

SHIFT = 4
_A = np.linspace(0, 2 * np.pi, 20, endpoint=False)
_RING = np.stack([np.cos(_A), np.zeros_like(_A), np.sin(_A)], 1)
_LAT = [lane_lateral(i) for i in range(4)]
_DIR = [(TRACK_END[i] - TRACK_START[i]) / np.linalg.norm(TRACK_END[i] - TRACK_START[i]) for i in range(4)]
_CROSS = np.linspace(0, 2 * np.pi, 10, endpoint=False)

RESULT_BGR = {E.PERFECT: (0, 237, 243), E.GREAT: (0, 255, 0), E.OKAY: (255, 207, 0), E.MISS: (40, 40, 230)}


@dataclass
class Drawable:
    lane: int
    t: float  # head (or tap) position
    tail_t: float | None = None  # None -> tap
    head: bool = True  # head sphere visible
    tail: bool = True
    alpha: float = 1.0
    outline: bool = True


@dataclass
class Style:
    note: tuple = (19, 226, 254)
    outline: tuple = (6, 59, 86)
    hold: tuple = (19, 226, 254)
    side: float = 0.82  # brightness of cylinder sides
    track: tuple = (141, 234, 253)
    track_alpha: float = 0.15
    button: tuple = (98, 95, 99)
    button_ring: tuple = (141, 234, 253)
    glow: tuple = (236, 231, 231)
    background: np.ndarray | tuple = (60, 20, 30)
    floor: tuple = (133, 21, 61)
    lane_notes: list | None = None  # optional per-lane colours
    lane_tracks: list | None = None
    lane_buttons: list | None = None
    base_alpha: float = 0.6
    base_side: float = 0.8
    tail_alpha: float = 0.75
    tail_plate: bool = False
    hold_outline: bool = False
    hold_alpha: float = 1.0  # the "Held Note Transparent" setting


def _poly(img, pts, col):
    cv2.fillConvexPoly(img, np.round(pts * (1 << SHIFT)).astype(np.int32), col, cv2.LINE_AA, SHIFT)


def _hull(p):
    return cv2.convexHull(p.astype(np.float32))[:, 0]


def _mul(c, k):
    return tuple(float(min(255, v * k)) for v in c)


def _blend(img, pts, col, alpha):
    if alpha >= 0.995:
        return _poly(img, pts, col)
    if alpha <= 0.01:
        return
    h, w = img.shape[:2]
    x0, y0 = np.maximum(np.floor(pts.min(0)).astype(int) - 2, 0)
    x1, y1 = np.minimum(np.ceil(pts.max(0)).astype(int) + 3, [w, h])
    if x1 <= x0 or y1 <= y0:
        return
    sub = img[y0:y1, x0:x1]
    over = sub.copy()
    _poly(over, pts - [x0, y0], col)
    cv2.addWeighted(over, alpha, sub, 1 - alpha, 0, sub)


def _cylinder(img, cam, c, r, h, col, side=0.82, alpha=1.0):
    ring = _RING * r
    top = cam.project(c + ring + [0, h / 2, 0])
    bot = cam.project(c + ring - [0, h / 2, 0])
    _blend(img, _hull(np.concatenate([top, bot])), _mul(col, side), alpha)
    _blend(img, top, col, alpha)


def _sphere(img, cam, c, r, col, side=0.82):
    z = cam.depth(c)
    p = cam.project(c)
    rp = cam.focal * r / max(np.sqrt(max(z * z - r * r, 0.1)), 0.1)
    s = 1 << SHIFT
    q = tuple(int(round(v * s)) for v in p)
    cv2.circle(img, q, int(rp * s), _mul(col, side), -1, cv2.LINE_AA, SHIFT)
    q2 = (q[0], int(round((p[1] - rp * 0.12) * s)))
    cv2.circle(img, q2, int(rp * 0.86 * s), col, -1, cv2.LINE_AA, SHIFT)


def _tube(img, cam, a, b, r, lane, col, alpha=1.0):
    sec = (_LAT[lane][None] * np.cos(_CROSS)[:, None] + np.array([[0, 1.0, 0]]) * np.sin(_CROSS)[:, None]) * r
    _blend(img, _hull(cam.project(np.concatenate([a + sec, b + sec]))), col, alpha)


def _lerp(a, b, t):
    return a + (b - a) * min(max(t, 0.0), 1.0)


def draw_scene(img, cam: Camera, style: Style, pressed=(0, 0, 0, 0)):
    """Background, floor, tracks and trigger buttons."""
    bg = style.background
    if isinstance(bg, np.ndarray):
        img[:] = bg if bg.shape == img.shape else cv2.resize(bg, img.shape[1::-1])
    else:
        img[:] = bg
    if style.floor is not None:
        a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
        disc = CENTER + np.stack([np.cos(a) * 37, np.full_like(a, -1.0), np.sin(a) * 37], 1)
        disc = disc[cam.depth(disc) > 1.0]
        if len(disc) > 2:
            _poly(img, _hull(cam.project(disc)), style.floor)
    for i in range(4):
        a, b = lane_point(i, np.array(0.0)), lane_point(i, np.array(1.12))
        w = _LAT[i] * 0.125
        _blend(img, _hull(cam.project(np.stack([a - w, a + w, b - w, b + w]))),
               style.lane_tracks[i] if style.lane_tracks else style.track, style.track_alpha)
        btn = style.lane_buttons[i] if style.lane_buttons else style.button_ring
        btn = tuple(b_ + (g - b_) * 0.9 * float(pressed[i]) for b_, g in zip(btn, style.glow))
        _cylinder(img, cam, TRACK_END[i] + [0, 0.28, 0], 1.25, 1.84, btn, style.base_side, style.base_alpha)
    draw_caps(img, cam, style, pressed)


def draw_caps(img, cam, style, pressed=(0, 0, 0, 0)):
    """Button caps stand taller than the notes, so they are drawn after them."""
    for i in range(4):
        col = tuple(b_ + (g - b_) * float(pressed[i]) for b_, g in zip(style.button, style.glow))
        _cylinder(img, cam, TRACK_END[i] + [0, 1.108, 0], 1.0, 0.318, col, 0.9)


def draw_note(img, cam, d: Drawable, style: Style):
    lane = d.lane
    col = style.lane_notes[lane] if style.lane_notes else None
    if d.tail_t is None:
        s = _lerp(0.25, 0.925, d.t)
        c = lane_point(lane, np.array(d.t), CENTER[1] + 0.25)
        col = col or style.note
        # Stacked bottom to top; the wider rings hide the body behind them.
        _cylinder(img, cam, c - [0, 0.387 * s, 0], 1.6 * s, 0.5 * s, style.outline)
        _cylinder(img, cam, c + [0, 0.164 * s, 0], 1.5 * s, 0.602 * s, col, style.side)
        _cylinder(img, cam, c + [0, 0.59 * s, 0], 1.6 * s, 0.25 * s, style.outline)
        _poly(img, cam.project(c + _RING * 1.5 * s + [0, 0.75 * s, 0]), col)
        return
    col = col or style.hold
    # Measured live: holds float at tap height; the head is a half ball on a thick
    # plate and the tail a see-through ball without one.
    y = CENTER[1] + 0.25
    body_head = min(d.t, 1.0) if not d.head else d.t
    a = lane_point(lane, np.array(max(d.tail_t, 0.0)), y)
    b = lane_point(lane, np.array(body_head), y)
    bs = _lerp(0.25, 0.65, d.t)
    r = 0.75 * bs
    if d.tail_t < body_head:
        if d.outline and style.hold_outline:
            for sgn in (-1, 1):
                o = _LAT[lane] * sgn * r * 1.15 - np.array([0, 0.5, 0])
                _tube(img, cam, a + o, b + o, 0.1 * bs, lane, style.outline)
        alpha = d.alpha * style.hold_alpha
        _tube(img, cam, a, b, r, lane, _mul(col, 0.8), alpha)
        _tube(img, cam, a, b, r * 0.45, lane, col, alpha * 0.4)
    if d.tail and d.tail_t >= 0:
        s = _lerp(0.383, 0.85, d.tail_t)
        if style.tail_plate:
            _cylinder(img, cam, a - [0, 0.3, 0], 1.625 * s, 0.5, style.outline)
        _blend(img, _hull(cam.project(a + _dome(1.45 * s, -1.45 * s))), col, style.tail_alpha)
    if d.head and d.t >= 0:
        s = _lerp(0.383, 0.85, d.t)
        h = 0.115 * s + 0.48
        _cylinder(img, cam, b - [0, h / 2, 0], 1.61 * s, h, style.outline)
        _poly(img, _hull(cam.project(b + _dome(1.42 * s))), col)


def _dome(r, h=0.0):
    """Points of a ball of radius ``r`` above height ``h``."""
    ys = np.linspace(h, r, 9)
    q = np.sqrt(np.maximum(r * r - ys * ys, 0))
    p = _RING[None] * q[:, None, None]
    p[..., 1] += ys[:, None]
    return p.reshape(-1, 3)


def draw_effect(img, cam, lane, col, age, beam=True, text=None, at=(0.0, 2.0), size=1.1):
    """Hit flash: expanding translucent ball, light beam, optional result text."""
    e = TRACK_END[lane]
    k = 1 - age
    if k <= 0:
        return
    p = cam.project(e)
    rp = cam.focal * (1.2 + 2.2 * age) / cam.depth(e)
    ang = _RING[:, [0, 2]] * rp
    _blend(img, p + ang, col, 0.55 * k)
    if beam:
        w = _LAT[lane] * 0.9 * k
        q = np.stack([e - w, e + w, e - w + [0, 12, 0], e + w + [0, 12, 0]])
        if (cam.depth(q) > 1).all():
            _blend(img, _hull(cam.project(q)), col, 0.45 * k)
    if text:
        q = cam.project(e + _LAT[lane] * at[0] + [0, at[1] + 2 * age, 0])
        sc = cam.height / 1080 * size
        org = (int(q[0] - 9 * sc * len(text)), int(q[1]))
        cv2.putText(img, text, org, cv2.FONT_HERSHEY_DUPLEX, sc, (0, 0, 0), max(1, int(5 * sc)), cv2.LINE_AA)
        cv2.putText(img, text, org, cv2.FONT_HERSHEY_DUPLEX, sc, col, max(1, int(2 * sc)), cv2.LINE_AA)


def game_drawables(game: E.Game):
    out = []
    for n in game.notes:
        if not n.is_hold:
            out.append(Drawable(n.lane, n.t))
            continue
        tt = game.tail_t(n)
        if n.state == E.PASSED:
            continue
        out.append(Drawable(n.lane, n.t, tt, head=n.state == E.PRE, tail=tt >= 0,
                            alpha=n.body_alpha, outline=n.state != E.HOLD_MISSED))
    out.sort(key=lambda d: d.t if d.tail_t is None else d.tail_t)
    return out


LIVE_BLUE, LIVE_RED = (255, 171, 82), (0, 0, 255)


def live_style():
    """Colours measured from RoBeats' Minimalist (Dark Mode) stage."""
    return Style(background=(0, 0, 0), floor=None, side=1.0, outline=(0, 64, 88), button=(50, 47, 48),
                 lane_notes=[LIVE_BLUE, LIVE_RED] * 2, lane_tracks=[(42, 32, 0), (0, 0, 42)] * 2, track_alpha=1.0,
                 lane_buttons=[(216, 176, 66), (32, 32, 220)] * 2, base_alpha=1.0, base_side=0.9, hold_alpha=0.6,
                 glow=(255, 255, 255))


class GameRenderer:
    def __init__(self, cam: Camera, style: Style | None = None):
        self.cam, self.style = cam, style or Style()
        self.base = np.zeros((cam.height, cam.width, 3), np.uint8)
        draw_scene(self.base, cam, self.style)
        self.img = self.base.copy()
        self.glow = np.zeros(4)

    def render(self, game: E.Game):
        img = self.img
        np.copyto(img, self.base)
        self.glow += (np.array(game.pressed, float) - self.glow) * 0.35
        for d in game_drawables(game):
            draw_note(img, self.cam, d, self.style)
        draw_caps(img, self.cam, self.style, self.glow)
        for lane, res, when in game.effects:
            age = (game.now - when) / 450
            draw_effect(img, self.cam, lane, RESULT_BGR[res], age, res != E.MISS, res.upper())
        for n in game.notes:
            if n.is_hold and n.state == E.HOLDING:
                draw_effect(img, self.cam, n.lane, RESULT_BGR[E.PERFECT], (game.now % 150) / 300, False)
        return img
