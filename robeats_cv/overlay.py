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

import cv2
import numpy as np

from .geometry import CENTER, TRACK_END, Camera, lane_point, roi

OFF, READY, REFUSED = 0, 1, 2
PANEL = 250  # px to the left of the lanes for the numbers
LOOKAHEAD = 10.0  # ms from drawing until the picture is on the monitor
SURE = 0.6
KINDS = ("TAP", "HOLD", "END")
GREEN, YELLOW, WHITE, DIM = (110, 230, 90, 255), (60, 210, 250, 255), (240, 240, 240, 255), (150, 150, 150, 255)
_A = np.linspace(0, 2 * np.pi, 16, endpoint=False)
_RING = np.stack([np.cos(_A), 0 * _A, np.sin(_A)], 1)


def area(rect):
    """(camera, overlay rect on screen) for a game window."""
    l, t, r, b = rect
    cam = Camera(r - l, b - t, offset=(l, t))
    x0, y0, x1, y1 = roi(cam)
    return cam, (max(l, x0 - PANEL), y0, x1, y1)


def note_box(cam, lane, kind, t):
    """Screen box of a note, from its known size in the game world."""
    c = lane_point(lane, np.array(t), CENTER[1] + 0.25)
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


def _text(img, s, x, y, col, scale=0.42):
    (w, h), base = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = int(x), int(y)
    cv2.rectangle(img, (x - 3, y - h - 3), (x + w + 3, y + base), (0, 0, 0, 170), -1)
    cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, 1, cv2.LINE_AA)


def draw(img, cam, origin, m, now, device=()):
    """Draw packet ``m`` for clock time ``now`` (ms) on a premultiplied BGRA image."""
    img[:] = 0
    o = np.array(origin, float)
    btn = cam.project(TRACK_END + [0, CENTER[1] + 0.25 - TRACK_END[0, 1], 0]) - o
    cv2.polylines(img, [np.round(btn).astype(np.int32)], False, WHITE, 1, cv2.LINE_AA)
    for i, (x, y) in enumerate(btn):
        on = m["down"][i]
        cv2.circle(img, (int(x), int(y)), 13, GREEN if on else (0, 0, 0, 190), -1, cv2.LINE_AA)
        cv2.circle(img, (int(x), int(y)), 13, WHITE, 1, cv2.LINE_AA)
        cv2.putText(img, m["keys"][i].upper(), (int(x) - 5, int(y) + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (0, 0, 0, 255) if on else WHITE, 1, cv2.LINE_AA)
    for lane, kind, arrival, score, used in m["notes"]:
        left = arrival - now
        t = 1 - left / m["travel"]
        if not 0.15 < t < 1.12:
            continue
        x0, y0, x1, y1 = note_box(cam, lane, kind, t) - np.tile(o, 2)
        col = DIM if not used else GREEN if score >= SURE else YELLOW
        cv2.rectangle(img, (int(x0) - 2, int(y0) - 2), (int(x1) + 2, int(y1) + 2), col, 1)
        s = f"{KINDS[kind]} {score:.0%}" + (f" {max(left, 0):.0f}ms" if used else " ignored")
        _text(img, s, x1 + 7 if lane > 1 else x0 - 9 - 7.3 * len(s), (y0 + y1) / 2 + 4, col)
    n = [q for q in m["notes"] if q[4]]
    rows = [("WATCH ONLY" if m["dry"] else "PLAYING", ""), ("presses", f"{m['presses']}"),
            ("notes tracked", f"{len(n)}"), ("unsure", f"{sum(q[3] < SURE for q in n)}"),
            ("travel time", f"{m['travel']:.0f} ms"), ("input delay", f"{m['latency']:.1f} ms"),
            ("game", f"{m['fps']:.0f} fps"), ("vision", f"{m['vision']:.1f} ms"), ("key lag p99", f"{m['lag']:.1f} ms"),
            ("timing", f"{m['offset']:+.0f} ms"), *device]
    cv2.rectangle(img, (8, 8), (208, 22 + 19 * len(rows)), (0, 0, 0, 170), -1)
    for i, (a, b) in enumerate(rows):
        y = 28 + 19 * i
        cv2.putText(img, a, (18, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, GREEN if i == 0 else DIM, 1, cv2.LINE_AA)
        cv2.putText(img, b, (128, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, WHITE, 1, cv2.LINE_AA)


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
