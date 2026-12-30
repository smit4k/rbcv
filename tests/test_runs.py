"""Labels made from a recorded run must match what was really on screen."""
import numpy as np

from robeats_cv import engine as E
from robeats_cv.geometry import T_MAX, T_MIN
from robeats_cv.player import Player
from robeats_cv.runs import label, pack, trusted, unpack
from robeats_cv.simulate import random_song
from test_player import oracle


def recorded(miss, watch=False, wrong=0.0, fps=160, every=8, seed=0):
    """Play a song and keep every 8th frame: (ts, detections, truth, truth body, player, key log)."""
    rng = np.random.default_rng(seed)
    game, player = E.Game(random_song(np.random.default_rng(seed + 9), 30, 9), 1500), Player()
    wall, sent, log, out, k = 0.0, [], [], [], 0
    while not game.finished:
        end = wall + 1000 / fps
        while not watch and (act := player.next_action()) and max(act[0], wall) < end:
            now = max(act[0], wall)
            player.commit(act, now)
            log.append((now, *act[:3]))
            sent.append((now + 6, act[1], act[2]))
        wall = end
        game.update(1000 / fps, [(l, d) for a, l, d in sent if a <= wall])
        sent = [s for s in sent if s[0] > wall]
        dets, body = oracle(game, rng, miss=0.02)
        player.on_frame(wall, dets, body)
        k += 1
        if k % every == 0:
            truth, tb = oracle(game, np.random.default_rng(0), noise_ms=0, miss=0)
            seen, _ = oracle(game, rng, miss=miss)
            seen = [[((q + 1) % 3 if rng.random() < wrong else q, t, s) for q, t, s in lane] for lane in seen]
            out.append((wall, seen, truth, tb))
    return *zip(*out), player, log


def score(ts, dets, truth, tb, player, log):
    ok, pts, body = label(ts, dets, player.P, log, player.latency)
    missing = extra = total = 0
    err, wrong_body = [], []
    for i in range(len(ts)):
        for lane in range(4):
            if not ok[i, lane]:
                continue
            real = [(k, t) for k, t, _ in truth[i][lane] if T_MIN + 0.01 < t < T_MAX - 0.01]
            mine = [(int(k), t) for k, t in pts[i, lane] if k >= 0]
            total += len(real)
            for k, t in real:
                d = [abs(t - q) for kk, q in mine if kk == k]
                if d and min(d) < 0.02:
                    err.append(min(d) * 1500)
                else:
                    missing += 1
            extra += sum(not any(kk == k and abs(q - t) < 0.02 for kk, q, _ in truth[i][lane]) for k, t in mine
                         if T_MIN + 0.01 < t < T_MAX - 0.01)
            wrong_body.append(np.abs(body[i, lane] - tb[i][lane]).mean())
    return dict(usable=ok.mean(), total=total, missing=missing, extra=extra, err=np.mean(err), body=np.mean(wrong_body))


def test_labels_match_the_screen():
    r = score(*recorded(miss=0.05))
    print(r)
    assert r["usable"] > 0.7 and r["total"] > 1000
    assert r["missing"] + r["extra"] < 0.005 * r["total"]
    assert r["err"] < 3 and r["body"] < 0.01


def test_labels_fill_in_what_the_detector_missed():
    r = score(*recorded(miss=0.35))
    print(r)
    assert r["usable"] > 0.5 and r["missing"] + r["extra"] < 0.01 * r["total"]


def test_unreliable_or_unplayed_runs_do_not_make_wrong_labels():
    for kw in (dict(miss=0.05, watch=True), dict(miss=0.1, wrong=0.2)):
        r = score(*recorded(**kw))
        print(kw, r)
        assert r["missing"] + r["extra"] < 0.01 * max(r["total"], 1) and r["body"] < 0.01


def test_strips_survive_saving():
    s = np.random.default_rng(0).integers(0, 255, (4, 256, 24, 3), np.uint8)
    assert (unpack(pack(s)) == s).all()


def test_a_new_model_must_be_better_everywhere():
    from robeats_cv.retrain import better
    sim = (2, 5000, 5010)
    assert better((9, 4.0), (3, 4.0), sim, sim)[0]
    assert better((0, 4.0), (0, 3.0), sim, (0, 5005, 5010))[0]
    assert not better((3, 4.0), (3, 4.0), sim, sim)[0]
    assert not better((3, 4.0), (5, 1.0), sim, sim)[0]
    assert not better((9, 4.0), (0, 1.0), sim, (3, 5000, 5010))[0]
    assert not better((9, 4.0), (0, 1.0), sim, (2, 4900, 5010))[0]


def test_runs_the_model_could_not_see_are_refused():
    def ask(blind=False, **kw):
        ts, dets, _, _, player, log = recorded(**kw)
        dets = [[[] for _ in range(4)] for _ in dets] if blind else dets
        ok, pts, _ = label(ts, dets, player.P, log, player.latency)
        return trusted(dets, ok, pts)
    assert ask(miss=0.02)
    assert not ask(miss=0.35)
    assert not ask(miss=0.02, blind=True)
