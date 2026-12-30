"""Real-time practice window: the engine port, drawn on screen and driven by real keys.

    python -m robeats_cv.simwindow songs/MondayNightMonstersHard.lua          # play it yourself
    python -m robeats_cv.simwindow songs/MondayNightMonstersHard.lua --bot    # let the bot play

With --bot the bot runs as a separate process and only sees the screen, exactly
as it would with the real game.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

from . import engine as E
from .geometry import Camera
from .render import GameRenderer, live_style
from .simulate import random_song

TITLE = "RoBeats practice window"


def play(song, prebuffer, keys="askl", size=(1600, 900), fps=165, wait=0.0):
    os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
    from .capture import set_dpi_aware
    set_dpi_aware()
    import pygame
    pygame.init()
    screen = pygame.display.set_mode(size, pygame.DOUBLEBUF, vsync=0)
    pygame.display.set_caption(TITLE)
    pygame.event.set_grab(False)
    lanes = {getattr(pygame, f"K_{k}"): i for i, k in enumerate(keys)}
    game = E.Game(song, prebuffer)
    ren = GameRenderer(Camera(*size), live_style())
    clock, start = pygame.time.Clock(), time.perf_counter()
    last, dts, quit_ = start, [], False
    while not game.finished and not quit_:
        ev = []
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                quit_ = True
            elif e.type in (pygame.KEYDOWN, pygame.KEYUP) and e.key in lanes:
                ev.append((lanes[e.key], e.type == pygame.KEYDOWN))
        now = time.perf_counter()
        if now - start < wait:
            last = now
            game.effects.clear()
        else:
            dts.append((now - last) * 1000)
            game.update((now - last) * 1000, ev)
            last = now
        img = ren.render(game)
        pygame.surfarray.blit_array(screen, img[..., ::-1].swapaxes(0, 1))
        pygame.display.flip()
        clock.tick(fps)
    pygame.quit()
    err = [e + 10 if k == "tap" else e - 10 for k, e in game.errors] or [0.0]
    return dict(accuracy=round(game.accuracy() * 100, 2), **game.counts, ghosts=game.ghosts, total=game.total,
                max_chain=game.max_chain, aim_bias=round(float(np.mean(err)), 2), aim_std=round(float(np.std(err)), 2),
                frame_ms=round(float(np.median(dts)), 2) if dts else None,
                not_perfect=[x for x in game.log if x[2] != E.PERFECT][:10])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("song", nargs="?", help="Lua song map; omitted = random song")
    ap.add_argument("--keys", default="askl")
    ap.add_argument("--fps", type=int, default=165)
    ap.add_argument("--nps", type=float, default=10)
    ap.add_argument("--seconds", type=float, default=45)
    ap.add_argument("--speed", type=float, default=1.0, help="note speed multiplier")
    ap.add_argument("--bot", action="store_true")
    a = ap.parse_args()
    if a.song:
        song, pre = E.load_song(a.song)
        song = [s for s in song if s[0] < a.seconds * 1000]
    else:
        song, pre = random_song(np.random.default_rng(1), a.seconds, a.nps), 1500.0
    bot = None
    if a.bot:
        bot = subprocess.Popen([sys.executable, "-c",
                                "import time,sys\n"
                                "from robeats_cv.capture import find_window\n"
                                "from robeats_cv.live import Live\n"
                                "from robeats_cv.detector import Detector\n"
                                "d=Detector()\n"
                                f"t={TITLE!r}\n"
                                "while not find_window(t): time.sleep(.1)\n"
                                f"print(Live(t,{a.keys!r},detector=d).run({a.seconds + 9}))"])
    r = play(song, pre / a.speed, a.keys, fps=a.fps, wait=6.0 if a.bot else 0.0)
    if bot:
        try:
            bot.wait(20)
        except subprocess.TimeoutExpired:
            bot.kill()
    print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
