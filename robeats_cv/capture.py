"""Screen capture with OS present timestamps, plus a lossless recorder."""
from __future__ import annotations

import argparse
import ctypes
import subprocess
import time
from ctypes import wintypes
from pathlib import Path

import numpy as np

user32 = ctypes.windll.user32


def set_dpi_aware():
    try:
        user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except Exception:
        pass


def find_window(title="Roblox"):
    """(hwnd, client rect l,t,r,b in screen pixels) of the window with this exact title."""
    hwnd = user32.FindWindowW(None, title)
    if not hwnd:
        return None
    rc, pt = wintypes.RECT(), wintypes.POINT(0, 0)
    user32.GetClientRect(hwnd, ctypes.byref(rc))
    user32.ClientToScreen(hwnd, ctypes.byref(pt))
    return hwnd, (pt.x, pt.y, pt.x + rc.right, pt.y + rc.bottom)


def is_foreground(hwnd):
    return user32.GetForegroundWindow() == hwnd


class Screen:
    """Latest-frame capture of a screen region.  ``grab`` -> (timestamp_ms, BGR) or None.

    Timestamps are QueryPerformanceCounter time, the same clock as time.perf_counter().
    """

    def __init__(self, region):
        import dxcam
        set_dpi_aware()
        self.region = tuple(int(v) for v in region)
        self.cam = dxcam.create(output_color="BGR")

    def grab(self):
        f = self.cam.grab(region=self.region)
        now = time.perf_counter() * 1000
        if f is None:
            return None
        ts = now
        try:
            s = self.cam._duplicator.ticks_to_seconds(self.cam._duplicator.latest_frame_ticks) * 1000
            if 0 <= now - s < 200:
                ts = s
        except Exception:
            pass
        return ts, f

    def close(self):
        self.cam.release()


def record(out, seconds, title="Roblox", dark_only=False, wait=600):
    """Record the window.  Its size is read when recording starts, not when armed."""
    set_dpi_aware()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    scr = enc = end = None
    stamps, armed = [], time.perf_counter()
    try:
        while time.perf_counter() < (end or armed + wait):
            win = find_window(title)
            if not win or not is_foreground(win[0]):  # never record other windows
                time.sleep(0.05)
                continue
            rect = win[1]
            if scr is None or (scr.region != rect and enc is None):
                if scr:
                    scr.close()
                scr = Screen(rect)
            elif scr.region != rect:
                print("window moved or resized; stopping early")
                break
            g = scr.grab()
            if g is None:
                time.sleep(0.0005)
                continue
            if dark_only and (g[1][::24, ::24].max(-1) > 30).mean() > 0.25:  # menus and lit stages
                continue
            if enc is None:
                h, w = g[1].shape[:2]
                enc = subprocess.Popen(
                    ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
                     "-r", "60", "-i", "-", "-c:v", "libx264rgb", "-preset", "ultrafast", "-qp", "0", str(out)],
                    stdin=subprocess.PIPE)
                end = time.perf_counter() + seconds
                print(f"recording {w}x{h}", flush=True)
            stamps.append(g[0])
            enc.stdin.write(g[1].tobytes())
    finally:
        if enc:
            enc.stdin.close()
            enc.wait()
        if scr:
            scr.close()
    if not stamps:
        print("nothing recorded")
        return
    np.save(out.with_suffix(".npy"), np.array(stamps))
    d = np.diff(stamps) if len(stamps) > 1 else np.array([0.0])
    print(f"{len(stamps)} frames {w}x{h}, median interval {np.median(d):.2f} ms, max {d.max():.1f} ms -> {out}")


def main():
    ap = argparse.ArgumentParser(description="Record the Roblox window losslessly")
    ap.add_argument("out")
    ap.add_argument("--seconds", type=float, default=40)
    ap.add_argument("--title", default="Roblox")
    ap.add_argument("--wait", type=float, default=600, help="give up after this many seconds")
    ap.add_argument("--dark-only", action="store_true", help="wait for, and keep only, dark-stage frames")
    a = ap.parse_args()
    record(a.out, a.seconds, a.title, a.dark_only, a.wait)


if __name__ == "__main__":
    main()
