"""Low-latency keyboard output through SendInput scan codes."""
from __future__ import annotations

import ctypes
from ctypes import wintypes

SCAN = {c: s for c, s in zip("qwertyuiop", range(0x10, 0x1A))}
SCAN |= {c: s for c, s in zip("asdfghjkl;", range(0x1E, 0x28))}
SCAN |= {c: s for c, s in zip("zxcvbnm,./", range(0x2C, 0x36))}


class _KI(ctypes.Structure):
    _fields_ = [("wVk", wintypes.WORD), ("wScan", wintypes.WORD), ("dwFlags", wintypes.DWORD),
                ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.c_size_t)]


class _MI(ctypes.Structure):
    _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG), ("mouseData", wintypes.DWORD),
                ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.c_size_t)]


class _U(ctypes.Union):
    _fields_ = [("ki", _KI), ("mi", _MI)]


class _INPUT(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("u", _U)]


class Keyboard:
    def __init__(self, keys="askl"):
        keys = keys.lower()
        if len(keys) != 4 or any(k not in SCAN for k in keys):
            raise ValueError("need exactly four lane keys, e.g. askl")
        self.ev = {(i, d): _INPUT(1, _U(ki=_KI(0, SCAN[k], 0x8 | (0 if d else 0x2), 0, 0)))
                   for i, k in enumerate(keys) for d in (True, False)}

    def send(self, lane, down):
        e = self.ev[lane, bool(down)]
        return ctypes.windll.user32.SendInput(1, ctypes.byref(e), ctypes.sizeof(_INPUT)) == 1
