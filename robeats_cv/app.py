"""Control window for the bot (Dear ImGui).

    python -m robeats_cv.app          # user version: play only
    python -m robeats_cv.app --dev    # dev version: also records runs and trains on them
"""
from __future__ import annotations

import argparse
import ctypes
import json
import multiprocessing as mp
import os
import shutil
import subprocess
import sys
import threading
import time
from importlib.util import find_spec
from pathlib import Path

from imgui_bundle import ImVec2, ImVec4, hello_imgui, imgui, immapp

from . import overlay as O
from . import retrain as R
from . import worker as W
from .keys import SCAN
from .runs import ENOUGH, MIN_SECONDS, RUNS, seconds

TITLE = "RBCV"
SETTINGS = Path(__file__).resolve().parent.parent / "settings.json"
T0, T1 = 0.22, 1.13  # part of the lane that is drawn

GREEN, AMBER, RED, GREY = (0.35, 0.85, 0.5, 1), (0.95, 0.75, 0.3, 1), (0.95, 0.4, 0.4, 1), (0.6, 0.63, 0.68, 1)
BLUE_NOTE, RED_NOTE = (0.32, 0.67, 1.0, 1), (1.0, 0.27, 0.27, 1)
START = (0.13, 0.42, 0.25), (0.16, 0.5, 0.3), (0.11, 0.36, 0.21)
STOP = (0.5, 0.17, 0.17), (0.6, 0.2, 0.2), (0.42, 0.14, 0.14)
STATES = {
    W.STOPPED: ("Stopped", GREY, "Press Start or F8."),
    W.LOADING: ("Loading", AMBER, "Loading the network onto the GPU..."),
    W.NO_WINDOW: ("Game not found", AMBER, "Open Roblox and RoBeats."),
    W.WAITING: ("Waiting for the game", AMBER, "Click the Roblox window to begin."),
    W.PLAYING: ("Playing", GREEN, "Switch away from Roblox to pause. F8 stops."),
    W.FAILED: ("Stopped by an error", RED, ""),
}


def valid_keys(keys):
    return len(keys) == 4 and len(set(keys)) == 4 and all(k in SCAN for k in keys)


class Runs:
    """Counts the recorded runs; a thread looks at the folder so drawing never waits for the disk."""

    def __init__(self, folder):
        self.folder, self.known = Path(folder), {}
        self.count = self.usable = self.megabytes = self.usable_seconds = 0
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while True:
            try:
                files = {f: f.stat() for f in self.folder.glob("run_*.npz")}
                for f, st in files.items():
                    if self.known.get(f, (None,))[0] != st.st_mtime:
                        self.known[f] = st.st_mtime, seconds(f)
                good = [self.known[f][1] for f in files if self.known[f][1] >= MIN_SECONDS]
                self.count, self.megabytes = len(files), sum(st.st_size for st in files.values()) / 1e6
                self.usable, self.usable_seconds = len(good), sum(good)
            except OSError:
                pass  # a file vanished while looking; the next look gets it right
            time.sleep(2)


class Trainer:
    """Runs ``retrain`` as a separate program and follows its progress lines."""

    first, cancelled, finished = "Starting", "Cancelled. The model was not changed.", None

    def __init__(self, folder, frames=None, epochs=None):
        self.args = [sys.executable, "-m", "robeats_cv.retrain", "--runs", str(folder)]
        self.args += (["--frames", str(frames)] if frames else []) + (["--epochs", str(epochs)] if epochs else [])
        self.proc, self.now, self.result, self.since = None, None, None, 0.0

    @property
    def busy(self):
        return self.now is not None

    def start(self):
        self.result, self.now, self.since = None, dict(step=self.first, part=0.0), time.time()
        self.proc = subprocess.Popen(self.args, cwd=SETTINGS.parent, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     text=True, encoding="utf8", errors="replace", creationflags=subprocess.CREATE_NO_WINDOW)
        threading.Thread(target=self._follow, args=(self.proc,), daemon=True).start()

    def _follow(self, proc):
        last, result = "", None
        with open(SETTINGS.parent / "training.log", "w", encoding="utf8") as log:
            for line in proc.stdout:
                log.write(line)
                log.flush()
                if line.startswith("@"):
                    m = json.loads(line[1:])
                    if m["step"] in ("done", "failed"):
                        result = m
                    else:
                        if m["step"] != self.now["step"]:
                            self.since = time.time()
                        self.now = m
                elif line.strip():
                    last = line.strip()
        if proc.wait() and not result:
            result = dict(step="failed", error=f"{last[:200]} (see training.log)")
        self.result = self.result or result or self.finished or dict(step="failed", error="Training ended early. See training.log.")
        self.now = None

    def stop(self):
        if self.busy and self.proc:
            self.result = dict(step="failed", error=self.cancelled)
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(self.proc.pid)], capture_output=True,
                           creationflags=subprocess.CREATE_NO_WINDOW)
            self.proc.wait()
            R.discard_new()


class Installer(Trainer):
    """Downloads PyTorch, which only training needs."""

    first, cancelled, finished = "Downloading PyTorch", "Download cancelled.", dict(step="installed")

    def __init__(self):
        super().__init__("")
        # --inexact: add to the environment this window is running from, never remove from it
        self.args = [shutil.which("uv") or "uv", "sync", "--inexact", "--extra", "train"]

    def start(self):
        try:
            super().start()
        except OSError:
            self.now, self.result = None, dict(step="failed", error="uv was not found, so PyTorch cannot be downloaded.")


def can_train():
    return bool(find_spec("torch") and find_spec("onnx"))


class App:
    def __init__(self, title="Roblox", dev=False, record=RUNS, frames=None, epochs=None):
        self.dev, self.can_train = dev, dev and can_train()
        self.name, record = (TITLE + " dev", record) if dev else (TITLE, None)
        self.cfg = dict(keys="askl", offset=0.0, variance=10.0, dry=False, overlay=False, save=True, runtime="onnx", device="")
        try:
            saved = json.loads(SETTINGS.read_text())
            self.cfg.update({k: type(v)(saved[k]) for k, v in self.cfg.items() if k in saved})
        except (OSError, ValueError, TypeError):
            pass
        if not valid_keys(self.cfg["keys"]):
            self.cfg["keys"] = "askl"
        if self.cfg["runtime"] not in ("onnx", "pytorch"):
            self.cfg["runtime"] = "onnx"
        self.keys = self.cfg["keys"]
        self.s = dict(state=W.LOADING)
        self.hidden = None
        self.port, self.overlay = mp.Value("i", 0), mp.Value("i", O.OFF)
        mp.Process(target=O.main, args=(self.port, self.overlay), daemon=True).start()
        self.conn, child = mp.Pipe()
        self.proc = mp.Process(target=W.main, args=(child, title, record, self.port), daemon=True)
        self.proc.start()
        child.close()
        self.send("cfg", self.cfg)
        self.training = False
        if dev:
            self.runs, self.trainer = Runs(record), Trainer(record, frames, epochs)
            self.installer = Installer()

    def send(self, cmd, arg):
        if cmd == "cfg" and not self.can_train:  # user version, or PyTorch is not installed
            arg = dict(arg, runtime="onnx")
        try:
            self.conn.send((cmd, arg))
        except OSError:
            self.s.update(state=W.FAILED, error="The bot process has stopped. Restart this window.")

    def receive(self):
        try:
            while self.conn.poll():
                self.s.update(self.conn.recv())
        except (EOFError, OSError):
            self.s.update(state=W.FAILED, error=self.s.get("error") or "The bot process has stopped. Restart this window.")

    def changed(self):
        self.send("cfg", dict(self.cfg))
        SETTINGS.write_text(json.dumps(self.cfg, indent=1))

    def follow_training(self):
        """Keep the bot off while training uses the GPU, and load the new model afterwards."""
        if self.dev and self.trainer.busy != self.training:
            self.training = self.trainer.busy
            if not self.training and (self.trainer.result or {}).get("kept"):
                self.send("reload", None)
            self.send("lock", self.training)

    def close(self):
        if self.dev:
            self.trainer.stop()
            self.installer.stop()
        self.conn.close()  # the bot sees this, releases its keys and exits
        self.proc.join(3)
        if self.proc.is_alive():
            self.proc.terminate()

    def hide_from_capture(self, on):
        """Keep this window out of the bot's view, even when it overlaps the lanes."""
        if on != self.hidden:
            hwnd = ctypes.windll.user32.FindWindowW(None, self.name)
            if hwnd and ctypes.windll.user32.SetWindowDisplayAffinity(hwnd, 0x11 if on else 0):
                self.hidden = on

    # -- drawing ----------------------------------------------------------
    def gui(self):
        self.receive()
        self.follow_training()
        state = self.s["state"]
        active = state in (W.PLAYING, W.WAITING, W.NO_WINDOW)
        self.hide_from_capture(active)

        name, col, hint = STATES[state]
        imgui.push_font(None, imgui.get_font_size() * 1.5)
        imgui.text_colored(ImVec4(*col), name)
        imgui.pop_font()
        if state == W.PLAYING and self.cfg["dry"]:
            hint = "Watching only: no keys are pressed. F8 stops."
        if self.training:
            hint = "Training is using the GPU. The bot can start again when it is done."
        imgui.text_wrapped(self.s.get("error", "") if state == W.FAILED else hint)
        imgui.spacing()

        imgui.begin_disabled(state == W.LOADING or self.training or not valid_keys(self.keys))
        for k, c in zip((imgui.Col_.button, imgui.Col_.button_hovered, imgui.Col_.button_active), STOP if active else START):
            imgui.push_style_color(k, ImVec4(*c, 1))
        if imgui.button("Stop  (F8)" if active else "Start  (F8)", ImVec2(-1, imgui.get_frame_height() * 1.6)):
            self.send("run", not active)
        imgui.pop_style_color(3)
        imgui.end_disabled()
        imgui.spacing()

        self.lanes(state == W.PLAYING)
        self.stats(state == W.PLAYING)
        imgui.separator_text("Settings")
        self.settings(active)
        if self.dev:
            imgui.separator_text("Training")
            self.train(active or state == W.LOADING)

    def lanes(self, live):
        d, p = imgui.get_window_draw_list(), imgui.get_cursor_screen_pos()
        w, h = imgui.get_content_region_avail().x, 11 * imgui.get_font_size()
        imgui.dummy(ImVec2(w, h))
        u32 = lambda c, a=1.0: imgui.get_color_u32(ImVec4(c[0], c[1], c[2], a))
        d.add_rect_filled(p, ImVec2(p.x + w, p.y + h), u32((0, 0, 0)), 6)
        lw, y = w / 4, lambda t: p.y + h * (min(max(t, T0), T1) - T0) / (T1 - T0)
        d.push_clip_rect(p, ImVec2(p.x + w, p.y + h), True)
        for i in range(4):
            c, x = BLUE_NOTE if i % 2 == 0 else RED_NOTE, p.x + lw * (i + 0.5)
            d.add_line(ImVec2(x, p.y), ImVec2(x, p.y + h), u32(c, 0.25), 2)
            d.add_circle(ImVec2(x, y(1.0)), lw * 0.24, u32(c, 0.8), 0, 2)
            label = self.cfg["keys"][i].upper()
            ts = imgui.calc_text_size(label)
            d.add_text(ImVec2(x - ts.x / 2, y(1.0) - ts.y / 2), u32((1, 1, 1), 0.8), label)
            notes = sorted(self.s.get("lanes", [[]] * 4)[i], key=lambda n: n[1]) if live else []
            for k, (kind, t) in enumerate(notes):  # a tail joins the next head below it, or the button
                if kind == 2:
                    end = next((q for kd, q in notes[k + 1:] if kd == 1), 1.0)
                    d.add_rect_filled(ImVec2(x - lw * 0.08, y(t)), ImVec2(x + lw * 0.08, y(end)), u32(c, 0.55))
            for kind, t in notes:
                r = lw * 0.2 * (0.7 if kind == 2 else 1)
                if kind == 0:
                    d.add_rect_filled(ImVec2(x - lw * 0.28, y(t) - 5), ImVec2(x + lw * 0.28, y(t) + 5), u32(c), 4)
                else:
                    d.add_circle_filled(ImVec2(x, y(t)), r, u32(c))
        d.pop_clip_rect()

    def stats(self, live):
        s = self.s
        rows = [("Notes planned" if self.cfg["dry"] else "Key presses", "presses", "{:.0f}"),
                ("Note travel time", "travel", "{:.0f} ms"), ("Input delay (measured)", "latency", "{:.0f} ms"),
                ("Game frame rate", "fps", "{:.0f} fps"), ("Vision time per frame", "vision", "{:.1f} ms")]
        if imgui.begin_table("stats", 2):
            for label, key, fmt in rows:
                imgui.table_next_column()
                imgui.text_disabled(label)
                imgui.table_next_column()
                imgui.text(fmt.format(s[key]) if key in s and (live or key == "presses") else "-")
            imgui.table_next_column()
            imgui.text_disabled("Vision runs on" + (f" ({s['runtime']})" if self.dev and "runtime" in s else ""))
            imgui.table_next_column()
            imgui.text(s.get("device", "-"))
            imgui.end_table()
        # A detector that cannot keep up drops frames, so the measured frame rate sinks towards its own speed.
        if live and s.get("vision", 0) > 0.75 * 1000 / max(s.get("fps", 0), 1):
            imgui.push_style_color(imgui.Col_.text, ImVec4(*AMBER))
            imgui.text_wrapped("Vision is too slow to see every frame. Lower the game's frame rate if hits are off.")
            imgui.pop_style_color()

    def settings(self, active):
        imgui.push_item_width(imgui.get_font_size() * 9)
        imgui.begin_disabled(active)
        ch, text = imgui.input_text("Lane keys, left to right", self.keys)
        if ch:
            self.keys = text.lower().replace(" ", "")[:4]
            if valid_keys(self.keys):
                self.cfg["keys"] = self.keys
                self.changed()
        self.device_menu(active)
        if self.dev:
            imgui.begin_disabled(active or self.training or self.s["state"] == W.LOADING)
            for value, label in (("onnx", "ONNX"), ("pytorch", "PyTorch")):
                imgui.begin_disabled(value == "pytorch" and not self.can_train)
                on = value == (self.cfg["runtime"] if self.can_train else "onnx")
                if imgui.radio_button(label, on) and not on:
                    self.cfg["runtime"] = value
                    self.changed()
                imgui.end_disabled()
                imgui.same_line()
            imgui.text("Vision runtime" if self.can_train else "Vision runtime (PyTorch is not installed)")
            imgui.end_disabled()
        if not valid_keys(self.keys):
            imgui.text_colored(ImVec4(*AMBER), "Enter four different keys, for example askl.")
        ch, v = imgui.checkbox("Watch only (press no keys)", self.cfg["dry"])
        if ch:
            self.cfg["dry"] = v
            self.changed()
        imgui.end_disabled()
        ch, v = imgui.checkbox("Debug overlay on the game", self.cfg["overlay"])
        if ch:
            self.cfg["overlay"] = v
            self.changed()
        if v and self.overlay.value == O.REFUSED:
            imgui.text_colored(ImVec4(*AMBER), "Off: Windows would not hide it from the bot.")
        _, v = imgui.slider_float("Timing", self.cfg["offset"], -30, 30, "%+.0f ms")
        self.cfg["offset"] = float(round(v))
        if imgui.is_item_edited():
            self.send("cfg", dict(self.cfg))
        if imgui.is_item_deactivated_after_edit():
            self.changed()
        imgui.same_line()
        if imgui.small_button("Reset"):
            self.cfg["offset"] = 0.0
            self.changed()
        imgui.text_disabled("+ presses later, - presses earlier")
        _, v = imgui.slider_float("Hit variance", self.cfg["variance"], 0, 30, "%.0f ms")
        self.cfg["variance"] = float(round(v))
        if imgui.is_item_edited():
            self.send("cfg", dict(self.cfg))
        if imgui.is_item_deactivated_after_edit():
            self.changed()
        imgui.text_disabled("each hit is randomly up to this early or late")
        imgui.pop_item_width()


    def device_menu(self, active):
        found, chosen = self.s.get("devices", []), self.cfg["device"]
        values = [""] + [name for name, _ in found]
        labels = ["Automatic (fastest)"] + [f"{kind}: {name}" for name, kind in found]
        now = values.index(chosen) if chosen in values else 0
        imgui.begin_disabled(active or self.training or self.s["state"] == W.LOADING)
        imgui.align_text_to_frame_padding()
        imgui.text("Run model on")
        imgui.same_line()
        imgui.set_next_item_width(-1)
        ch, i = imgui.combo("##device", now, labels)
        imgui.end_disabled()
        if ch and i != now:
            self.cfg["device"] = values[i]
            self.changed()

    def install(self):
        i = self.installer
        if i.busy:
            imgui.text(f"{i.now['step']}... {int(time.time() - i.since)} s")
            imgui.same_line()
            if imgui.small_button("Cancel"):
                threading.Thread(target=i.stop, daemon=True).start()
            return
        if i.result and i.result["step"] == "installed":
            i.result, self.can_train = None, can_train()
        imgui.text_wrapped("Training needs PyTorch and an NVIDIA card. Playing does not.")
        if imgui.button("Download PyTorch (about 3 GB)", ImVec2(-1, imgui.get_frame_height() * 1.3)):
            i.start()
        if i.result and i.result["step"] == "failed":
            imgui.push_style_color(imgui.Col_.text, ImVec4(*AMBER))
            imgui.text_wrapped(i.result["error"])
            imgui.pop_style_color()

    def train(self, active):
        r, t = self.runs, self.trainer
        size = f"{r.megabytes / 1000:.1f} GB" if r.megabytes >= 1000 else f"{r.megabytes:.0f} MB"
        imgui.text(f"{r.count} run{'' if r.count == 1 else 's'} recorded, {size}")
        imgui.same_line()
        if imgui.small_button("Open folder"):
            r.folder.mkdir(parents=True, exist_ok=True)
            os.startfile(r.folder)
        ready = r.usable_seconds >= ENOUGH
        length = f"{int(r.usable_seconds) // 60}:{int(r.usable_seconds) % 60:02d}"
        imgui.text_disabled(f"{r.usable} can be used for training ({length} min)")
        ch, v = imgui.checkbox("Record new runs", self.cfg["save"])
        if ch:
            self.cfg["save"] = v
            self.changed()

        if not self.can_train:
            self.install()
            return
        now = t.now
        if now:
            took, part = time.time() - t.since, now["part"]
            left = took * (1 - part) / part if part > 0.03 else None
            text = f"{now['step']}  {part:.0%}" if part else f"{now['step']}..."
            if left is not None and now["step"] == "Training":
                text += f"  ({max(1, round(left / 60))} min left, then testing)"
            imgui.progress_bar(part, ImVec2(-1, 0), "")
            imgui.text(text)
            imgui.same_line()
            if imgui.small_button("Cancel"):
                threading.Thread(target=t.stop, daemon=True).start()
            return
        imgui.begin_disabled(active or not ready)
        if imgui.button("Train on my runs", ImVec2(-1, imgui.get_frame_height() * 1.3)):
            t.start()
        imgui.end_disabled()
        if not ready:
            imgui.text_wrapped(f"Record at least {ENOUGH} seconds of play first. Runs saved before this feature do not count.")
        elif active:
            imgui.text_disabled("Stop the bot to train.")
        res = t.result
        if res and res["step"] == "failed":
            imgui.push_style_color(imgui.Col_.text, ImVec4(*AMBER))
            imgui.text_wrapped(res["error"])
            imgui.pop_style_color()
        elif res:
            imgui.push_style_color(imgui.Col_.text, ImVec4(*(GREEN if res["kept"] else AMBER)))
            imgui.text_wrapped(("New model in use: " if res["kept"] else "Kept the old model: ") + res["why"] + ".")
            imgui.pop_style_color()
            imgui.text_disabled("Mistakes, old and new model:")
            imgui.text_disabled("your runs %d and %d, simulator %d and %d" % (*res["real"], *res["sim"]))
        if R.OLD.with_suffix(".onnx").exists() and R.OLD.exists():
            imgui.begin_disabled(active)
            if imgui.small_button("Swap back to the previous model"):
                R.undo()
                t.result = None
                self.send("reload", None)
            imgui.end_disabled()


def theme():
    st = imgui.get_style()
    st.frame_rounding, st.frame_border_size, st.window_padding = 5, 1, ImVec2(12, 12)
    C = imgui.Col_
    for k, c in ((C.window_bg, 0x0B0B0C), (C.frame_bg, 0x151517), (C.frame_bg_hovered, 0x1D1D20),
                 (C.frame_bg_active, 0x242428), (C.border, 0x29292D), (C.separator, 0x1D1D20)):
        st.set_color_(k, ImVec4((c >> 16) / 255, (c >> 8 & 255) / 255, (c & 255) / 255, 1))


def runner(app):
    p = hello_imgui.RunnerParams()
    p.app_window_params.window_title = app.name
    p.app_window_params.window_geometry.size = (420, 920 if app.dev else 640)
    p.app_window_params.top_most = True
    p.ini_folder_type = hello_imgui.IniFolderType.temp_folder
    p.fps_idling.enable_idling = True
    p.fps_idling.fps_idle = 30
    p.callbacks.setup_imgui_style = theme
    p.callbacks.show_gui = app.gui
    p.callbacks.before_exit = app.close
    return p


def main():
    ap = argparse.ArgumentParser(description="Control window for RBCV.")
    ap.add_argument("--title", default="Roblox", help="title of the game window")
    ap.add_argument("--dev", action="store_true", help="record runs and offer training on them")
    ap.add_argument("--record", metavar="FOLDER", default=str(RUNS), help="where runs are saved (dev)")
    ap.add_argument("--frames", type=int, help="generated frames for training (dev, default 50000)")
    ap.add_argument("--epochs", type=int, help="training rounds (dev, default 14)")
    a = ap.parse_args()
    immapp.run(runner(App(a.title, a.dev, a.record, a.frames, a.epochs)))


if __name__ == "__main__":
    mp.freeze_support()
    main()
