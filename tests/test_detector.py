"""The exported model must give the same answers as the one that was trained, without needing PyTorch."""
import subprocess
import sys

import cv2
import numpy as np
import pytest

from robeats_cv import engine as E
from robeats_cv.detector import CPU, Detector, devices
from robeats_cv.geometry import STRIP_LEN, STRIP_WID, Camera, strip_maps
from robeats_cv.render import GameRenderer, live_style
from robeats_cv.simulate import random_song

CPU_NAME = next(name for name, _, provider in devices() if provider == CPU)


def frames(n=25):
    cam = Camera()
    game, ren, maps = E.Game(random_song(np.random.default_rng(3), 12, 9), 1500), GameRenderer(cam, live_style()), strip_maps(cam)
    for _ in range(n):
        for _ in range(6):
            game.update(60, ())
        s = cv2.remap(ren.render(game), *maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        yield s.reshape(4, STRIP_LEN, STRIP_WID, 3)


def test_exported_model_matches_the_trained_one():
    pytest.importorskip("torch")
    from robeats_cv.model import TorchDetector
    new, old, notes = Detector(device=CPU_NAME), TorchDetector(device="cpu"), 0
    for s in frames():
        a, b = new(s)[0], old(s)[0]
        for lane in range(4):
            assert [k for k, _, _ in a[lane]] == [k for k, _, _ in b[lane]]
            assert np.allclose([q[1:] for q in a[lane]], [q[1:] for q in b[lane]], atol=1e-4)
            notes += len(a[lane])
    assert notes > 100


def test_playing_does_not_need_pytorch():
    code = ("import sys; sys.modules['torch'] = sys.modules['onnx'] = None\n"
            "import robeats_cv.live, robeats_cv.worker, robeats_cv.app, robeats_cv.simulate\n"
            "from robeats_cv.detector import Detector; Detector()")
    subprocess.run([sys.executable, "-c", code], check=True)


def test_unknown_device_is_reported():
    with pytest.raises(RuntimeError):
        Detector(device="no such device")
