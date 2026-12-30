"""Track geometry: where a note at progress ``t`` on lane ``i`` appears on screen.

Numbers come from the official open-source RoBeats engine template
(spotco/RobeatsCustomServerTemplate).  ``t`` is the engine's note parameter:
0 at spawn, 1 on the trigger button, and linear in *time*.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

CENTER = np.array([9.665, 3.0815, -9.745])
TRACK_START = np.array([[7.5264, 2.995, -9.2289], [7.9835, 2.995, -8.6056],
                        [8.5286, 2.995, -8.0606], [9.1519, 2.995, -7.6034]])
TRACK_END = np.array([[-22.5366, 2.995, 15.4432], [-20.4015, 2.995, 17.9799],
                      [-18.0569, 2.995, 20.3245], [-15.5202, 2.995, 22.4596]])

# Lane strip: what the detector sees.
STRIP_LEN, STRIP_WID = 256, 24
T_MIN, T_MAX = 0.22, 1.14
HALF_WIDTH = 2.0  # studs either side of the lane centre
BIN_T = (T_MAX - T_MIN) / STRIP_LEN
T_CENTERS = T_MIN + (np.arange(STRIP_LEN) + 0.5) * BIN_T


@dataclass
class Camera:
    """Roblox camera.  Defaults were fitted to live RoBeats gameplay (0.2 px error).

    The open-source template uses fov 70, pos (-36.5, 14, 36.5), look (-17.5, 0, 17.5),
    which is about 55 px off in the live game.
    """
    width: int = 1920
    height: int = 1080
    fov: float = 70.554  # vertical, degrees
    pos: tuple = (-37.784, 13.988, 37.784)  # relative to CENTER
    look: tuple = (-18.929, 0.0, 18.929)
    offset: tuple = (0.0, 0.0)  # pixel offset of the game view in the capture

    def __post_init__(self):
        eye = CENTER + np.asarray(self.pos, float)
        fwd = CENTER + np.asarray(self.look, float) - eye
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, [0.0, 1.0, 0.0])
        right /= np.linalg.norm(right)
        self.eye, self.fwd, self.right = eye, fwd, right
        self.up = np.cross(right, fwd)
        self.focal = self.height / 2 / np.tan(np.radians(self.fov) / 2)

    def project(self, p):
        """World points (...,3) -> pixels (...,2)."""
        d = np.asarray(p, float) - self.eye
        z = np.maximum(d @ self.fwd, 1e-3)
        x = self.width / 2 + self.focal * (d @ self.right) / z + self.offset[0]
        y = self.height / 2 - self.focal * (d @ self.up) / z + self.offset[1]
        return np.stack([x, y], -1)

    def depth(self, p):
        return (np.asarray(p, float) - self.eye) @ self.fwd

    def to_json(self):
        return dict(width=self.width, height=self.height, fov=self.fov,
                    pos=list(self.pos), look=list(self.look), offset=list(self.offset))


def lane_point(lane, t, y=None):
    p = TRACK_START[lane] + (TRACK_END[lane] - TRACK_START[lane]) * np.asarray(t, float)[..., None]
    if y is not None:
        p = p.copy()
        p[..., 1] = y
    return p


def lane_lateral(lane):
    d = TRACK_END[lane] - TRACK_START[lane]
    lat = np.cross(d / np.linalg.norm(d), [0.0, 1.0, 0.0])
    return lat / np.linalg.norm(lat)


def strip_maps(cam: Camera, crop=(0, 0)):
    """cv2.remap maps, shape (4*STRIP_LEN, STRIP_WID); lanes are stacked."""
    off = (np.arange(STRIP_WID) + 0.5) / STRIP_WID * 2 - 1
    maps = []
    for lane in range(4):
        centre = lane_point(lane, T_CENTERS)[:, None, :]
        lat = lane_lateral(lane)[None, None, :] * (off * HALF_WIDTH)[None, :, None]
        maps.append(cam.project(centre + lat))
    m = np.concatenate(maps, 0).astype(np.float32)
    return m[..., 0] - crop[0], m[..., 1] - crop[1]


def roi(cam: Camera, pad=4):
    """Smallest capture rectangle (l, t, r, b) covering every lane strip."""
    x, y = strip_maps(cam)
    x0, y0 = int(cam.offset[0]), int(cam.offset[1])
    l = max(x0, int(np.floor(x.min())) - pad)
    t = max(y0, int(np.floor(y.min())) - pad)
    r = min(x0 + cam.width, int(np.ceil(x.max())) + pad)
    b = min(y0 + cam.height, int(np.ceil(y.max())) + pad)
    return l, t, r, b


def fit_camera(points: dict, width, height, offset=(0, 0), init: Camera | None = None):
    """Fit fov, pitch, height and distance to clicked trigger/spawn points.

    ``points`` maps (lane, t) -> (x, y) in capture pixels.
    Returns (camera, rms error in pixels).
    """
    cam = init or Camera(width, height, offset=offset)
    diag = np.array([-1.0, 0.0, 1.0])
    keys = list(points)
    world = np.stack([lane_point(l, np.array(t)) for l, t in keys])
    target = np.array([points[k] for k in keys], float)

    def build(v):
        fov, dist, up, look = v
        return Camera(width, height, float(fov), tuple(diag * dist + [0, up, 0]),
                      tuple(diag * look), tuple(offset))

    v = np.array([cam.fov, -cam.pos[0], cam.pos[1], -cam.look[0]], float)
    lam = 1e-2
    res = lambda v: (build(v).project(world) - target).ravel()
    r = res(v)
    for _ in range(200):
        J = np.stack([(res(v + e) - r) / 1e-4 for e in np.eye(4) * 1e-4], 1)
        A = J.T @ J
        step = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-9), -J.T @ r)
        cand = v + step
        ok = 15 < cand[0] < 120 and cand[1] > cand[3] + 1 and cand[2] > 1
        rc = res(cand) if ok else None
        if ok and rc @ rc < r @ r:
            done = abs(r @ r - rc @ rc) < 1e-10
            v, r, lam = cand, rc, max(lam / 3, 1e-9)
            if done:
                break
        else:
            lam *= 4
            if lam > 1e9:
                break
    return build(v), float(np.sqrt((r @ r) / len(keys)))


def save_camera(cam, path):
    Path(path).write_text(json.dumps(cam.to_json(), indent=2))


def load_camera(path):
    d = json.loads(Path(path).read_text())
    for k in ("pos", "look", "offset"):
        d[k] = tuple(d[k])
    return Camera(**d)
