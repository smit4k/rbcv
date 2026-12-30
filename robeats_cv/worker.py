"""The bot as a background process, driven over a pipe by the control window.

Keeping it out of the window's process means drawing can never delay a key press.
The network stays loaded between songs, so starting is instant.
"""
from __future__ import annotations

import ctypes
import json
import socket
import time
import traceback
from pathlib import Path

import cv2
import numpy as np

from .runs import pack

STOPPED, LOADING, NO_WINDOW, WAITING, PLAYING, FAILED = "stopped", "loading", "no_window", "waiting", "playing", "failed"
F8 = 0x77
MAX_SNAPS = 12000  # about 10 minutes; keeps a forgotten bot from filling memory


class Worker:
    def __init__(self, conn, title, record=None, port=None):
        self.conn, self.title, self.record = conn, title, record
        self.cfg = dict(keys="askl", offset=0.0, variance=10.0, dry=False, overlay=False, save=True, runtime="onnx", device="")
        self.port, self.sock = port, socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setblocking(False)
        self.want = self.f8 = self.locked = False
        self.latency, self.presses, self.state, self.sent = 25.0, 0, None, 0.0
        self.rect, self.reload, self.loaded = None, False, None

    def status(self, state, force=False, **kw):
        if force or state != self.state or kw:
            self.state = state
            self.conn.send(dict(state=state, **kw))

    def pump(self):
        """Handle messages from the window and the global F8 key."""
        want = self.want
        while self.conn.poll():
            cmd, arg = self.conn.recv()
            if cmd == "cfg":
                self.cfg.update(arg)
            elif cmd == "run":
                want = arg
            elif cmd == "lock":  # training is using the GPU
                self.locked = arg
            elif cmd == "reload":
                self.reload = True
        down = bool(ctypes.windll.user32.GetAsyncKeyState(F8) & 0x8000)
        if down and not self.f8:
            want = not want
        self.f8 = down
        want = want and not self.locked
        if want and not self.want:
            self.presses = 0
        self.want = want

    def tick(self, live):
        from .capture import find_window, is_foreground
        self.pump()
        p = live.player
        p.cfg.offset_ms, p.cfg.variance_ms = self.cfg["offset"], self.cfg["variance"]
        self.status(PLAYING, presses=self.presses + p.stats["presses"], travel=p.P, latency=p.latency,
                    fps=1000 / max(p.frame_ms, 1), vision=float(np.median(live.proc[-200:])) if live.proc else 0.0,
                    lanes=[[(int(k), float(t)) for k, t, _ in d] for d in live.dets])
        if self.cfg["overlay"] and self.port and self.port.value:
            self.show(live)
        if self.saving and live.last and len(live.proc) >= self.snap_at and len(self.snaps) < MAX_SNAPS:
            self.snap_at = len(live.proc) + 8
            ts, strip = live.strip
            self.strips.append((ts, p.P, p.latency, pack(strip)))
            small = cv2.resize(live.last[1], None, fx=0.5, fy=0.5)
            self.snaps.append((live.last[0], cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 90])[1]))
        win = find_window(self.title)
        # Leaving the game or resizing it ends the session; the main loop starts a fresh one.
        return self.want and bool(win) and is_foreground(win[0]) and win[1] == self.rect

    def show(self, live):
        """Send the overlay everything it draws.  Never waits; a lost packet does not matter."""
        p, notes = live.player, []
        for lane in range(4):
            tracks = [tr for tr in p.tracks[lane] if tr.fired is None]
            notes += [(lane, tr.kind, tr.arrival, tr.score, True) for tr in tracks]
            for kind, t, score in live.dets[lane]:
                a = p.last_ts + (1 - t) * p.P
                if all(abs(a - tr.arrival) > 45 for tr in p.tracks[lane]):
                    notes.append((lane, int(kind), a, float(score), False))
        m = dict(rect=self.rect, travel=p.P, latency=p.latency, fps=1000 / max(p.frame_ms, 1), notes=notes,
                 vision=float(np.median(live.proc[-200:])) if live.proc else 0.0, down=list(p.down),
                 lag=float(np.percentile(live.lag[-200:], 99)) if live.lag else 0.0, keys=self.cfg["keys"],
                 presses=self.presses + p.stats["presses"], dry=self.cfg["dry"], offset=self.cfg["offset"])
        try:
            self.sock.sendto(json.dumps(m, default=float).encode(), ("127.0.0.1", self.port.value))
        except OSError:
            pass

    def play(self, rect):
        from .live import Live
        from .player import Config
        self.rect = rect
        cfg = Config(latency_ms=self.latency, offset_ms=self.cfg["offset"], variance_ms=self.cfg["variance"])
        live = Live(self.title, self.cfg["keys"], None, cfg, self.cfg["dry"], self.det)
        self.snaps, self.strips, self.snap_at, log = [], [], 0, []
        self.saving = bool(self.record and self.cfg["save"])
        if self.saving:
            commit = live.player.commit
            live.player.commit = lambda act, now: (log.append((now, *act[:3])), commit(act, now))
        try:
            live.run(poll=self.tick)
        finally:
            if self.snaps:
                self.save(log)
            self.presses += live.player.stats["presses"]
            self.latency = live.player.latency

    def save(self, log):
        """Small snapshots and the key log show the game's own verdicts; the lane strips are for training."""
        out = Path(self.record)
        out.mkdir(parents=True, exist_ok=True)
        path = out / time.strftime("run_%Y%m%d_%H%M%S.npz")
        part = path.with_name("saving.npz")  # renamed when complete, so a half-written run is never read
        np.savez(part, ts=[t for t, _ in self.snaps], log=np.array(log, float),
                 dry=self.cfg["dry"], jpg=np.concatenate([j.ravel() for _, j in self.snaps]), size=[j.size for _, j in self.snaps],
                 strip_ts=[q[0] for q in self.strips], strip_travel=[q[1] for q in self.strips],
                 strip_latency=[q[2] for q in self.strips], strip_size=[q[3].size for q in self.strips],
                 strip_png=np.concatenate([q[3] for q in self.strips]))
        part.replace(path)

    def load(self):
        self.status(LOADING)
        self.reload, self.loaded = False, self.choice()
        runtime, want = self.loaded
        self.det = None
        # If the choice does not work here, something that does is used; the window shows what is really running.
        if runtime == "pytorch":
            try:
                from .model import TorchDetector, torch_devices
                found = torch_devices()
                self.det = TorchDetector(device=next((d[2] for d in found if d[0] == want), None))
            except Exception:
                traceback.print_exc()
        if self.det is None:
            from .detector import Detector, devices
            found = devices()
            try:
                self.det = Detector(device=want if any(d[0] == want for d in found) else None)
            except RuntimeError:
                traceback.print_exc()
                self.det = Detector()
        self.status(STOPPED, device=self.det.device, runtime=self.det.runtime, devices=[d[:2] for d in found])

    def choice(self):
        return self.cfg["runtime"], self.cfg["device"]

    def loop(self):
        from .capture import find_window, is_foreground, set_dpi_aware
        set_dpi_aware()
        self.status(LOADING)
        self.conn.poll(2)  # the window sends its settings first; they say which runtime to load
        while True:
            self.pump()
            if self.reload or self.choice() != self.loaded:
                self.load()
            win = find_window(self.title)
            if not self.want:
                if self.state != FAILED:
                    self.status(STOPPED)
            elif not win:
                self.status(NO_WINDOW)
            elif not is_foreground(win[0]) or win[1][2] - win[1][0] < 200:
                self.status(WAITING)
            else:
                try:
                    self.play(win[1])
                except (EOFError, BrokenPipeError):
                    raise
                except Exception as e:
                    traceback.print_exc()
                    self.want = False
                    self.status(FAILED, error=f"{type(e).__name__}: {e}")
            time.sleep(0.02)


def main(conn, title, record=None, port=None):
    try:
        w = Worker(conn, title, record, port)
        w.loop()
    except (EOFError, BrokenPipeError, KeyboardInterrupt):
        pass  # the window closed
    except Exception as e:
        traceback.print_exc()
        try:
            conn.send(dict(state=FAILED, error=f"{type(e).__name__}: {e}"))
        except OSError:
            pass
