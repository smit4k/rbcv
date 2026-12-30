"""Debug overlay: what the bot sees, drawn over the game.

A click-through window in its own process.  It is hidden from screen capture, so
the bot never sees its own boxes; if Windows refuses that, it is not shown at all.
Data arrives over loopback UDP, which can drop a packet but never block the bot.
Boxes are placed from each note's arrival time, so they move smoothly between packets.
"""
from __future__ import annotations

import ctypes
import json
import multiprocessing as mp
import socket
import time
from ctypes import wintypes
from functools import lru_cache

import cv2
import numpy as np

from .geometry import BIN_T, CENTER, T_MIN, TRACK_END, Camera, lane_lateral, lane_point, roi

OFF, READY, REFUSED = 0, 1, 2
PANEL = 250  # px to the left of the lanes for the numbers, on a 1080p game
LOOKAHEAD = 10.0  # ms from drawing until the picture is on the monitor
SURE = 0.6
KINDS = ("TAP", "HOLD", "END")
COLORS = ((90, 245, 150), (255, 120, 205), (50, 175, 255))  # BGR; none is a RoBeats lane colour
WHITE, GRAY, BLACK = (240, 240, 240), (150, 150, 150), (0, 0, 0)
FONT = cv2.FONT_HERSHEY_SIMPLEX
TRAIL, TRAIL_MS = 16, 25  # dots behind a note, and the time between them
RING_MS, FLASH_MS = 700.0, 220.0
_A = np.linspace(0, 2 * np.pi, 16, endpoint=False)
_RING = np.stack([np.cos(_A), 0 * _A, np.sin(_A)], 1)
_B = np.linspace(0, 2 * np.pi, 40, endpoint=False)
_SMOOTH = np.stack([np.cos(_B), 0 * _B, np.sin(_B)], 1)
_LAT = [lane_lateral(i) for i in range(4)]
Y = CENTER[1] + 0.25  # height at which notes travel
BUTTONS = TRACK_END + [0, Y - TRACK_END[0, 1], 0]


# -- what to draw -------------------------------------------------------------
def spans(body, thresh=0.5, shortest=10):
    """[(lane, t0, t1)] where the network sees a hold body.  ``body``: (4, STRIP_LEN) probabilities."""
    out = []
    for lane, on in enumerate(np.asarray(body) > thresh):
        edge = np.flatnonzero(np.diff(np.concatenate([[False], on, [False]]).astype(np.int8)))
        out += [(lane, round(T_MIN + a * BIN_T, 4), round(T_MIN + b * BIN_T, 4))
                for a, b in zip(edge[::2], edge[1::2]) if b - a >= shortest]
    return out


def packet(p, dets, body):
    """What the bot knows after its latest frame, small enough for one UDP packet."""
    notes, plans, step = [], [], max(1, round(TRAIL_MS / p.frame_ms))
    for lane in range(4):
        for tr in p.tracks[lane]:
            if tr.fired is None:
                trail = [round(t, 4) for t in tr.t[-1 - step::-step][:TRAIL]]
                notes.append((lane, tr.kind, tr.arrival, tr.score, tr.id, trail))
        for kind, t, score in dets[lane]:  # seen, but not followed
            a = p.last_ts + (1 - t) * p.P
            if all(abs(a - tr.arrival) > 45 for tr in p.tracks[lane]):
                notes.append((lane, int(kind), a, float(score), 0, []))
        nxt = p._next(lane)
        if nxt is not None:
            plans.append((lane, nxt.kind, p._when(nxt, nxt.kind != 0)))
    return dict(ts=p.last_ts, travel=p.P, latency=p.latency, fps=1000 / max(p.frame_ms, 1), notes=notes, plans=plans,
                holds=spans(body) if body is not None else [], down=list(p.down), pressed=list(p.down_at))


# -- drawing, on a premultiplied BGRA image -----------------------------------
def area(rect):
    """(camera, overlay rect on screen) for a game window."""
    l, t, r, b = rect
    cam = Camera(r - l, b - t, offset=(l, t))
    x0, y0, x1, y1 = roi(cam)
    return cam, (max(l, x0 - int(PANEL * scale(cam))), y0, x1, y1)


def scale(cam):
    return max(1.0, cam.height / 1080)


def note_box(cam, lane, kind, t):
    """Screen box of a note, from its known size in the game world."""
    c = lane_point(lane, np.array(t), Y)
    k = min(max(t, 0.0), 1.0)
    if kind == 0:
        s = 0.25 + 0.675 * k
        p = np.concatenate([c + _RING * 1.6 * s + [0, 0.72 * s, 0], c + _RING * 1.6 * s - [0, 0.64 * s, 0]])
    else:
        s = 0.383 + 0.467 * k
        top = c + _RING * 0.75 * 1.45 * s + [0, 0.96 * s, 0]
        low = c + _RING * 1.61 * s - [0, 0.115 * s + 0.48, 0] if kind == 1 else c + _RING * 1.02 * s - [0, 1.03 * s, 0]
        p = np.concatenate([top, c + _RING * 1.45 * s, low])
    q = cam.project(p)
    return (*q.min(0), *q.max(0))


def _ink(col, a=1.0):
    return col[0] * a, col[1] * a, col[2] * a, 255 * a


def _pts(p):
    return [np.round(p * 16).astype(np.int32)]


def _tint(img, x0, y0, x1, y1, col, a):
    """Lay a see-through rectangle over what is already drawn."""
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), max(x1, 0), max(y1, 0)
    part = img[y0:y1, x0:x1]
    if part.size:
        cv2.convertScaleAbs(part, part, 1 - a)
        cv2.add(part, _ink(col, a), part)


@lru_cache(1024)
def _letters(s, col, size):
    """(coloured letters, how much of the picture behind stays visible, rows above the baseline)"""
    (w, h), base = cv2.getTextSize(s, FONT, size, 1)
    mask = np.zeros((h + base + 4, w + 4), np.uint8)
    cv2.putText(mask, s, (1, h + 2), FONT, size, 255, 1, cv2.LINE_AA)
    return (mask[..., None] * (np.array(_ink(col)) / 255)).astype(np.uint8), cv2.merge([255 - mask] * 4), h + 2


def _write(img, s, x, y, col, size):
    """Text.  cv2.putText gets the opacity of see-through images wrong, so it only makes the letters."""
    ink, behind, up = _letters(s, col, size)
    x, y = int(x) - 1, int(y) - up
    cut = slice(max(-y, 0), max(img.shape[0] - y, 0)), slice(max(-x, 0), max(img.shape[1] - x, 0))
    ink, behind = ink[cut], behind[cut]
    x, y = max(x, 0), max(y, 0)
    part = img[y:y + ink.shape[0], x:x + ink.shape[1]]
    if part.size:
        part[:] = cv2.add(cv2.multiply(part, behind, scale=1 / 255), ink)


def _width(s, size):
    return cv2.getTextSize(s, FONT, size, 1)[0][0]


def _corners(img, x0, y0, x1, y1, col, k):
    n = max(4, int(min(x1 - x0, y1 - y0) * 0.28))
    for x, dx in ((x0, n), (x1, -n)):
        for y, dy in ((y0, n), (y1, -n)):
            cv2.polylines(img, [np.array([[x + dx, y], [x, y], [x, y + dy]])], False, col, k, cv2.LINE_AA)


def _dashes(img, x0, y0, x1, y1, col, k, n=6):
    for x in range(x0, x1, 2 * n):
        for y in (y0, y1):
            cv2.line(img, (x, y), (min(x + n, x1), y), col, k)
    for y in range(y0, y1, 2 * n):
        for x in (x0, x1):
            cv2.line(img, (x, y), (x, min(y + n, y1)), col, k)


def _chip(img, taken, lane, box, text, score, col, s):
    """Name tag on a box.  Nearer notes are placed first; one that would cover another is left out."""
    size, h = 0.4 * s, int(17 * s)
    w = _width(text, size) + int(10 * s)
    x0, y0, x1, y1 = box
    # Inner lanes: on top of the box.  Outer lanes: beside it, clear of the lane next door.
    if lane in (1, 2):
        x, y = x0 if lane == 2 or w <= x1 - x0 else x1 - w, y0 - h - 3 if y0 > h + 3 else y1 + 3
    else:
        x, y = x0 - w - 5 if lane == 0 else x1 + 5, (y0 + y1 - h) // 2
    x, y = min(max(x, 0), img.shape[1] - w), max(y, 0)
    if any(x < q[2] and q[0] < x + w and y < q[3] and q[1] < y + h for q in taken):
        return
    taken.append((x, y, x + w, y + h))
    cv2.rectangle(img, (x, y), (x + w - 1, y + h - 1), _ink(col), -1)
    _write(img, text, x + 5 * s, y + h - 5 * s, BLACK, size)
    bar = max(2, int(2 * s))  # confidence
    cv2.rectangle(img, (x, y + h - bar), (x + w - 1, y + h - 1), _ink(BLACK, 0.75), -1)
    cv2.rectangle(img, (x, y + h - bar), (x + int((w - 1) * min(score, 1)), y + h - 1), _ink(WHITE), -1)


def draw(img, cam, origin, m, now, device=()):
    """Draw packet ``m`` for clock time ``now`` (ms)."""
    img[:] = 0
    o, s = np.array(origin, float), scale(cam)
    line = max(2, round(2 * s))
    at = lambda p: cam.project(p) - o

    boxes = []
    for lane, kind, arrival, score, name, trail in m["notes"]:
        t = 1 - (arrival - now) / m["travel"]
        if not 0.15 < t < 1.12:
            continue
        box = np.round(np.array(note_box(cam, lane, kind, t)) - np.tile(o, 2)).astype(int) + [-3, -3, 3, 3]
        boxes.append((t, lane, kind, score, name, box.tolist()))
        if trail:
            p = lane_point(lane, np.array(trail), Y)
            size = np.maximum(24, cam.focal * 2.1 / cam.depth(p)).astype(int).tolist()
            for i, (q, r) in enumerate(zip(_pts(at(p))[0].tolist(), size)):
                if q[1] < box[1] * 16:
                    cv2.circle(img, q, r, _ink(COLORS[kind], 0.9 * (1 - i / TRAIL)), -1, cv2.LINE_AA, 4)

    moved = (now - m["ts"]) / m["travel"]
    for lane, t0, t1 in m["holds"]:
        t0 = t0 + moved if t0 > T_MIN + BIN_T else t0  # the far end of a hold may still be out of sight
        t = np.clip([t0, t1 + moved], 0, 1)
        half = _LAT[lane] * (0.75 * (0.25 + 0.4 * t))[:, None]
        c = lane_point(lane, t, Y)
        q = _pts(at(np.stack([c[0] - half[0], c[0] + half[0], c[1] + half[1], c[1] - half[1]])))
        cv2.fillPoly(img, q, _ink(COLORS[1], 0.38), cv2.LINE_AA, 4)
        cv2.polylines(img, q, True, _ink(COLORS[1], 0.9), 1, cv2.LINE_AA, 4)

    boxes.sort(reverse=True)  # nearest first
    for t, lane, kind, score, name, box in boxes:
        if not name:
            _dashes(img, *box, _ink(GRAY), 1)
            continue
        _tint(img, *box, COLORS[kind], 0.16)
        if score >= SURE:
            _corners(img, *box, _ink(COLORS[kind]), line)
        else:
            _dashes(img, *box, _ink(COLORS[kind]), line)

    btn = at(BUTTONS)
    flat = lambda lane, r: _pts(at(BUTTONS[lane] + _SMOOTH * r))
    for lane, when in enumerate(m["pressed"]):
        age = (now - when) / FLASH_MS
        if 0 <= age < 1:
            cv2.fillPoly(img, flat(lane, 1.6 + 0.9 * age), _ink(WHITE, 0.6 * (1 - age)), cv2.LINE_AA, 4)
    wait = {}
    for lane, kind, when in m["plans"]:  # closes on the button at the moment the key is due
        left = max(when - now, 0.0)
        wait[lane] = left
        if left < RING_MS:
            k = left / RING_MS
            cv2.polylines(img, flat(lane, 1.6 + 1.2 * k), True, _ink(COLORS[kind], 1 - 0.8 * k), line, cv2.LINE_AA, 4)
    cv2.polylines(img, _pts(btn), False, _ink(WHITE, 0.45), 1, cv2.LINE_AA, 4)

    taken, r = [], int(13 * s)
    for lane, (x, y) in enumerate(np.round(btn).astype(int).tolist()):
        on, key = m["down"][lane], m["keys"][lane].upper()
        cv2.circle(img, (x, y), r, _ink(WHITE) if on else _ink(BLACK, 0.75), -1, cv2.LINE_AA)
        cv2.circle(img, (x, y), r, _ink(WHITE), 1, cv2.LINE_AA)
        _write(img, key, x - _width(key, 0.45 * s) / 2, y + 5 * s, BLACK if on else WHITE, 0.45 * s)
        taken.append((x - r, y - r, x + r, y + r))
        if lane in wait:
            text = f"{wait[lane]:.0f} ms"
            w, y = _width(text, 0.42 * s) + int(10 * s), y + r + int(5 * s)
            box = (x - w // 2, y, x - w // 2 + w, y + int(17 * s))
            cv2.rectangle(img, box[:2], box[2:], _ink(BLACK, 0.85), -1)
            _write(img, text, box[0] + 5 * s, box[3] - 5 * s, WHITE, 0.42 * s)
            taken.append(box)
    for t, lane, kind, score, name, box in boxes:
        if name:
            _chip(img, taken, lane, box, f"{KINDS[kind]} #{name} {score:.2f}", score, COLORS[kind], s)

    known = [n for n in m["notes"] if n[4]]
    unsure = sum(n[3] < SURE for n in known)
    device = dict(device)
    rows = [("notes", f"{len(known)}" + (f"  ({unsure} unsure)" if unsure else "")),
            ("vision", f"{m['vision']:.1f} ms  {m['runtime']}"), ("game", f"{m['fps']:.0f} fps"),
            ("input delay", f"{m['latency']:.0f} ms")]
    if device:
        rows.append(("PC", "  ".join(f"{k} {device[k].split()[0]}" for k in ("CPU", "GPU") if k in device)))
    x, y, dy = int(8 * s), int(8 * s), 19 * s
    _tint(img, x, y, x + int(210 * s), y + int(34 * s + dy * len(rows)), BLACK, 0.65)
    cv2.rectangle(img, (x, y), (x + line, y + int(34 * s + dy * len(rows)) - 1), _ink(COLORS[0]), -1)
    _write(img, m["mode"], x + 12 * s, y + 20 * s, COLORS[0], 0.45 * s)
    for i, (a, b) in enumerate(rows):
        _write(img, a, x + 12 * s, y + 41 * s + dy * i, GRAY, 0.42 * s)
        _write(img, b, x + 92 * s, y + 41 * s + dy * i, WHITE, 0.42 * s)


class _BMI(ctypes.Structure):
    _fields_ = [("size", wintypes.DWORD), ("w", wintypes.LONG), ("h", wintypes.LONG), ("planes", wintypes.WORD),
                ("bits", wintypes.WORD), ("comp", wintypes.DWORD), ("image", wintypes.DWORD), ("xp", wintypes.LONG),
                ("yp", wintypes.LONG), ("used", wintypes.DWORD), ("important", wintypes.DWORD), ("pal", wintypes.DWORD)]


class Layer:
    """Per-pixel transparent, click-through, always-on-top window."""

    def __init__(self):
        P = ctypes.c_void_p
        self.u, self.g = u, g = ctypes.WinDLL("user32", use_last_error=True), ctypes.WinDLL("gdi32")
        u.CreateWindowExW.restype = u.GetDC.restype = g.CreateCompatibleDC.restype = P
        u.CreateWindowExW.argtypes = [wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
                                      *[ctypes.c_int] * 4, P, P, P, P]
        u.GetDC.argtypes = u.DestroyWindow.argtypes = [P]
        u.ShowWindow.argtypes = [P, ctypes.c_int]
        u.SetWindowDisplayAffinity.argtypes = [P, wintypes.DWORD]
        u.UpdateLayeredWindow.argtypes = [P, P, P, P, P, P, wintypes.DWORD, P, wintypes.DWORD]
        u.PeekMessageW.argtypes = [P, P, wintypes.UINT, wintypes.UINT, wintypes.UINT]
        u.DispatchMessageW.argtypes = [P]
        g.CreateCompatibleDC.argtypes = g.DeleteObject.argtypes = [P]
        g.SelectObject.argtypes, g.SelectObject.restype = [P, P], P
        g.CreateDIBSection.argtypes, g.CreateDIBSection.restype = [P, P, wintypes.UINT, P, P, wintypes.DWORD], P
        # layered | transparent to clicks | topmost | tool window | never activated
        self.hwnd = u.CreateWindowExW(0x080800A8, "Static", "RBCV overlay", 0x80000000, 0, 0, 1, 1,
                                      None, None, None, None)
        self.hidden = bool(self.hwnd and u.SetWindowDisplayAffinity(self.hwnd, 0x11))
        self.dc, self.bmp, self.rect, self.visible = g.CreateCompatibleDC(None), None, None, False

    def resize(self, rect):
        self.rect = rect
        w, h = rect[2] - rect[0], rect[3] - rect[1]
        bits, old = ctypes.c_void_p(), self.bmp
        info = _BMI(40, w, -h, 1, 32)
        self.bmp = self.g.CreateDIBSection(self.dc, ctypes.byref(info), 0, ctypes.byref(bits), None, 0)
        self.g.SelectObject(self.dc, self.bmp)
        if old:
            self.g.DeleteObject(old)
        self.img = np.frombuffer((ctypes.c_uint8 * (w * h * 4)).from_address(bits.value), np.uint8).reshape(h, w, 4)

    def push(self):
        l, t, r, b = self.rect
        dst, size, src = wintypes.POINT(l, t), wintypes.SIZE(r - l, b - t), wintypes.POINT(0, 0)
        blend = (ctypes.c_ubyte * 4)(0, 0, 255, 1)
        self.u.UpdateLayeredWindow(self.hwnd, None, ctypes.byref(dst), ctypes.byref(size), self.dc,
                                   ctypes.byref(src), 0, blend, 2)
        self.show(True)

    def show(self, on):
        if on != self.visible:
            self.u.ShowWindow(self.hwnd, 8 if on else 0)
            self.visible = on

    def pump(self):
        msg = wintypes.MSG()
        while self.u.PeekMessageW(ctypes.byref(msg), None, 0, 0, 1):
            self.u.DispatchMessageW(ctypes.byref(msg))


def main(port, status):
    from .capture import set_dpi_aware
    from .device import Device
    set_dpi_aware()
    ctypes.windll.winmm.timeBeginPeriod(1)
    layer = Layer()
    status.value = READY if layer.hidden else REFUSED
    if not layer.hidden:
        return
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", port.value))
    port.value = sock.getsockname()[1]
    sock.setblocking(False)
    device = Device()
    parent, m, got, rect, cam = mp.parent_process(), None, 0.0, None, None
    while parent.is_alive():
        try:
            while True:
                m, got = json.loads(sock.recv(65535)), time.perf_counter()
        except (BlockingIOError, ConnectionResetError):
            pass
        layer.pump()
        if m is None or time.perf_counter() - got > 0.3:
            layer.show(False)
            time.sleep(0.03)
            continue
        if m["rect"] != rect:
            rect = m["rect"]
            cam, box = area(rect)
            layer.resize(box)
        draw(layer.img, cam, layer.rect[:2], m, time.perf_counter() * 1000 + LOOKAHEAD, device.rows)
        layer.push()
        time.sleep(0.01)
