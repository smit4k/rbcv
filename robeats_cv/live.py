"""Real-time loop: capture -> detect -> plan -> press.

The capture/detect loop runs on the main thread; a high-priority sender thread
fires key events at their planned times, so a slow frame never delays a hit.
"""
from __future__ import annotations

import argparse
import ctypes
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from .capture import Screen, find_window, is_foreground, set_dpi_aware
from .detector import Detector
from .geometry import STRIP_LEN, STRIP_WID, Camera, load_camera, roi, strip_maps
from .keys import Keyboard
from .player import Config, Player

STOP_KEY = 0x77  # F8


def now_ms():
    return time.perf_counter() * 1000


class Live:
    def __init__(self, title="Roblox", keys="askl", camera=None, cfg=None, dry=False, detector=None):
        set_dpi_aware()
        win = find_window(title)
        if not win:
            raise SystemExit(f"No window titled {title!r} - open the game first.")
        self.hwnd, (l, t, r, b) = win
        if camera and Path(camera).exists():
            self.cam = load_camera(camera)
        else:
            self.cam = Camera(r - l, b - t, offset=(l, t))
        self.region = roi(self.cam)
        self.maps = strip_maps(self.cam, self.region[:2])
        self.det = detector or Detector()
        self.player = Player(cfg)
        self.kb = Keyboard(keys)
        self.dry = dry
        self.lock = threading.Lock()
        self.running = True
        self.lag, self.proc, self.dets = [], [], [[]] * 4
        self.last = self.strip = self.body = None

    def _sender(self):
        ctypes.windll.kernel32.SetThreadPriority(ctypes.windll.kernel32.GetCurrentThread(), 15)
        while self.running:
            wait = 1.0
            with self.lock:
                act = self.player.next_action()
                now = now_ms()
                if act and act[0] <= now:
                    if self.dry or is_foreground(self.hwnd):
                        if not self.dry:
                            self.kb.send(act[1], act[2])
                        self.lag.append(now - act[0])
                    self.player.commit(act, now)
                    continue
                if act:
                    wait = min(1.0, act[0] - now)
            if wait > 0.6:
                time.sleep(0.0005)
            elif wait > 0:
                end = now_ms() + wait
                while now_ms() < end:
                    pass

    def _release(self):
        with self.lock:
            for lane in self.player.release_all():
                if not self.dry:
                    self.kb.send(lane, False)

    def run(self, seconds=None, on_frame=None, poll=None):
        """Play until F8 or ``seconds``.  ``poll(self)`` replaces F8: called every 30 ms, False stops."""
        sys.setswitchinterval(2e-4)
        ctypes.windll.winmm.timeBeginPeriod(1)
        scr = Screen(self.region)
        th = threading.Thread(target=self._sender, daemon=True)
        th.start()
        start, frames, report, polled, seen = now_ms(), 0, now_ms(), 0.0, None
        try:
            while seconds is None or now_ms() - start < seconds * 1000:
                if poll:
                    if now_ms() - polled > 30:
                        polled = now_ms()
                        if not poll(self):
                            break
                elif ctypes.windll.user32.GetAsyncKeyState(STOP_KEY) & 0x8000:
                    break
                if not is_foreground(self.hwnd):
                    self._release()
                    time.sleep(0.05)
                    continue
                g = scr.grab()
                if g is None:
                    time.sleep(0.0002)
                    continue
                ts, img = g
                self.last = g
                t0 = now_ms()
                s = cv2.remap(img, *self.maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                s = s.reshape(4, STRIP_LEN, STRIP_WID, 3)
                # Another window's redraw also yields a "new" frame.  Counting those would
                # corrupt the measured frame time, so repeats are skipped (but not for long:
                # the player still needs frames to retire notes that have gone).
                if seen is not None and ts - seen[0] < 110 and np.array_equal(s, seen[1]):
                    continue
                seen = ts, s
                dets, body = self.det(s)
                with self.lock:
                    self.player.on_frame(ts, dets, body)
                self.proc.append(now_ms() - t0)
                frames += 1
                self.dets, self.body, self.strip = dets, body, (ts, s)
                if on_frame:
                    on_frame(ts, s, dets)
                if not poll and now_ms() - report > 5000:
                    report = now_ms()
                    p = self.player
                    print(f"presses {p.stats['presses']:4d}  travel {p.P:6.0f} ms  latency {p.latency:5.1f} ms  "
                          f"frame {p.frame_ms:4.1f} ms  vision {np.median(self.proc[-300:]):.1f} ms", flush=True)
        except KeyboardInterrupt:
            pass
        finally:
            self.running = False
            th.join(1)
            self._release()
            scr.close()
            ctypes.windll.winmm.timeEndPeriod(1)
        return dict(frames=frames, presses=self.player.stats["presses"], travel=self.player.P,
                    latency=self.player.latency, vision_ms=float(np.median(self.proc)) if self.proc else None,
                    vision_p99=float(np.percentile(self.proc, 99)) if self.proc else None,
                    sender_lag_p99=float(np.percentile(self.lag, 99)) if self.lag else None)


def main():
    ap = argparse.ArgumentParser(description="Play RoBeats from the screen.  F8 stops.")
    ap.add_argument("--title", default="Roblox")
    ap.add_argument("--keys", default="askl", help="lane keys, left to right")
    ap.add_argument("--camera", default="camera.json")
    ap.add_argument("--latency", type=float, default=25.0)
    ap.add_argument("--offset", type=float, default=0.0, help="ms; + presses later, - earlier")
    ap.add_argument("--variance", type=float, default=10.0, help="ms; each hit is randomly up to this early or late, 0 = off")
    ap.add_argument("--dry", action="store_true", help="watch and plan, but press nothing")
    ap.add_argument("--seconds", type=float)
    a = ap.parse_args()
    cfg = Config(latency_ms=a.latency, offset_ms=a.offset, variance_ms=a.variance)
    print(Live(a.title, a.keys, a.camera, cfg, a.dry).run(a.seconds))


if __name__ == "__main__":
    main()
