"""The overlay's data and drawing, on made-up detections (no window, no GPU)."""
import json

import numpy as np

from robeats_cv import overlay as O
from robeats_cv.geometry import T_CENTERS
from robeats_cv.player import Config, Player

P = 1500.0


def watch(ms=900, body=None):
    """A tap in lane 1 and a hold in lane 2, followed for ``ms``."""
    p = Player(Config(travel_ms=P, adapt=False))
    for ts in np.arange(0, ms, 6.0):
        t = 0.25 + ts / P
        dets = [[], [(0, t, 0.9)], [(1, t, 0.8), (2, t - 0.2, 0.5)], []]
        p.on_frame(ts, [[d for d in lane if d[1] > 0.22] for lane in dets])
    return p, dets


def test_hold_spans():
    body = np.zeros((4, len(T_CENTERS)))
    body[2, 50:120] = 0.9
    body[1, 30:35] = 0.9  # too short to be a hold
    (lane, t0, t1), = O.spans(body)
    assert lane == 2 and abs(t0 - T_CENTERS[50]) < 0.01 and abs(t1 - T_CENTERS[119]) < 0.01


def test_notes_keep_their_number():
    ids = [{n[4]: n[:2] for n in O.packet(*watch(ms), None)["notes"]} for ms in (600, 900)]
    assert len(ids[0]) == 3 and 0 not in ids[0] and ids[0] == ids[1]


def test_packet_fits_and_draws():
    p, dets = watch()
    dets[3].append((0, 0.5, 0.45))  # seen in one frame only: not followed
    body = np.zeros((4, len(T_CENTERS)))
    body[2, 100:180] = 1
    data = json.dumps(dict(O.packet(p, dets, body), mode="PLAYING", keys="askl", vision=2.0, runtime="ONNX"), default=float).encode()
    assert len(data) < 8000
    m = json.loads(data)
    assert [n[0] for n in m["notes"] if not n[4]] == [3]
    assert sorted(q[0] for q in m["plans"]) == [1, 2]
    for size in ((1280, 720), (1920, 1080), (3840, 2160)):
        cam, (l, t, r, b) = O.area((100, 50, 100 + size[0], 50 + size[1]))
        img = np.zeros((b - t, r - l, 4), np.uint8)
        O.draw(img, cam, (l, t), m, m["ts"] + 10, [("CPU", "14%"), ("GPU", "38%")])
        assert img.any()
        # Windows needs colours already multiplied by their opacity
        assert (img[..., :3].max(-1).astype(int) <= img[..., 3].astype(int) + 2).all()
