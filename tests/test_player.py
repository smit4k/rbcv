"""Tracker/planner against the engine port, using noisy oracle detections (no GPU)."""
import random

import numpy as np
import pytest

from robeats_cv import engine as E
from robeats_cv.geometry import T_CENTERS, T_MAX, T_MIN
from robeats_cv.player import Config, Player, Track
from robeats_cv.simulate import SONGS, random_song


def oracle(game, rng, noise_ms=2.0, miss=0.02):
    dets, body = [[] for _ in range(4)], np.zeros((4, len(T_CENTERS)))
    for n in game.notes:
        pts = []
        if not n.is_hold:
            pts.append((0, n.t))
        else:
            tail = game.tail_t(n)
            if n.state == E.PRE:
                pts.append((1, n.t))
            if tail >= 0 and n.state != E.PASSED:
                pts.append((2, tail))
            if n.state in (E.PRE, E.HOLDING):
                body[n.lane, (T_CENTERS > tail) & (T_CENTERS < min(n.t, 1))] = 1
        for k, t in pts:
            t += rng.normal(0, noise_ms) / game.prebuffer
            if T_MIN < t < T_MAX and rng.random() > miss:
                dets[n.lane].append((k, t, 0.9))
    return dets, body


def play(song, pre, fps, seed=0, latency=(5, 9), cfg=None, **kw):
    rng = np.random.default_rng(seed)
    game, player = E.Game(song, pre), Player(cfg)
    wall, sent, pending = 0.0, [], []
    while not game.finished:
        dt = 1000 / fps * max(0.3, 1 + rng.normal(0, 0.08))
        end, now = wall + dt, wall
        while True:
            act = player.next_action()
            ta = max(act[0], now) if act else 1e18
            tp = max(pending[0][0], now) if pending else 1e18
            if min(ta, tp) >= end:
                break
            if tp <= ta:
                now = tp
                player.on_frame(*pending.pop(0)[1:])
            else:
                now = ta
                player.commit(act, now)
                sent.append((now + rng.uniform(*latency), act[1], act[2]))
        wall = end
        game.update(dt, [(l, d) for a, l, d in sent if a <= wall])
        sent = [s for s in sent if s[0] > wall]
        pending.append((wall + rng.uniform(4, 9), wall, *oracle(game, rng, **kw)))
    return game, player


def test_judge_windows_match_engine():
    assert E.judge(40) == E.PERFECT and E.judge(41) == E.GREAT
    assert E.judge(-20) == E.GREAT and E.judge(-19) == E.PERFECT
    assert E.judge(260) == E.OKAY and E.judge(261) is None and E.judge(-141) is None


def test_idle_misses_everything():
    g = E.Game([(0, 0, 0), (500, 1, 300)])
    while not g.finished:
        g.update(16.7)
    assert g.counts[E.MISS] == 3 and g.accuracy() == 0


def test_ghost_tap_breaks_chain():
    g = E.Game([(0, 0, 0), (2000, 0, 0)])
    while g.now < E.COUNTDOWN_MS - 10:
        g.update(10)
    g.update(10, [(0, True)])
    assert g.chain == 1
    g.update(10, [(0, False)])
    g.update(10, [(2, True)])
    assert g.chain == 0 and g.ghosts == 1


@pytest.mark.parametrize("fps", [60, 165])
@pytest.mark.parametrize("name", ["MondayNightMonstersNormal", "MondayNightMonstersHard"])
def test_official_maps(name, fps):
    song, pre = E.load_song(SONGS / f"{name}.lua")
    g, _ = play(song, pre, fps)
    assert g.counts[E.MISS] == g.counts[E.OKAY] == 0, g.log[-5:]
    assert g.accuracy() > 0.99


@pytest.mark.parametrize("nps,pre,fps", [(8, 1500, 60), (12, 900, 60), (16, 700, 165), (20, 500, 165)])
def test_random_maps_and_unknown_speed(nps, pre, fps):
    song = random_song(np.random.default_rng(nps), 40, nps, min_gap=85)
    g, p = play(song, pre, fps, seed=nps)
    bad = [x for x in g.log if x[2] in (E.MISS, E.OKAY)]
    assert not bad, bad[:6]
    assert abs(p.P / pre - 1) < 0.02
    assert g.accuracy() > 0.985


@pytest.mark.parametrize("extra", [0, 25, 45])
def test_latency_is_learned(extra):
    song = random_song(np.random.default_rng(3), 30, 5)
    g, p = play(song, 1500, 60, latency=(3 + extra, 6 + extra))
    late = [r for r in g.log[len(g.log) // 3:] if r[2] != E.PERFECT]
    assert len(late) <= 2, (late[:5], p.latency)


def test_variance_spreads_hits_without_misses():
    song = random_song(np.random.default_rng(4), 60, 8)
    spread = []
    for ms in (0, 10):
        random.seed(1)
        g, p = play(song, 1500, 165, cfg=Config(variance_ms=ms))
        assert g.counts[E.MISS] == g.counts[E.OKAY] == 0, g.log[-5:]
        assert g.accuracy() > 0.985
        err = np.array([e + 10 if k == "tap" else e - 10 for k, e in g.errors])
        assert abs(err.mean()) < 4
        spread.append(err.std())
    assert spread[1] > spread[0] + 1


def test_variance_is_fixed_per_note_and_bounded():
    p = Player(Config(variance_ms=10))
    devs = []
    for _ in range(500):
        tr = Track(0, arrival=1000.0)
        when = p._when(tr, True)
        assert when == p._when(tr, True)
        devs.append(when - (1000 + 10 - p.latency))
    assert -10 <= min(devs) < -5 and 5 < max(devs) <= 10
