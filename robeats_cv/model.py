"""Lane-strip note detector: a small CNN that outputs a 1-D timeline per lane."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .geometry import BIN_T, STRIP_LEN, STRIP_WID, T_MIN

KINDS = 3  # tap, hold head, hold tail
OUT = KINDS * 2 + 1  # heat, sub-bin offset, body mask
WEIGHTS = Path(__file__).with_name("weights.pt")


def _conv(i, o, k=3, stride=1, pad=1, dil=1):
    return nn.Sequential(nn.Conv2d(i, o, k, stride, pad, dil, bias=False), nn.BatchNorm2d(o), nn.SiLU(True))


class Res1d(nn.Module):
    def __init__(self, c, dil):
        super().__init__()
        self.a = nn.Conv1d(c, c, 5, padding=2 * dil, dilation=dil, bias=False)
        self.n = nn.BatchNorm1d(c)
        self.b = nn.Conv1d(c, c, 1)

    def forward(self, x):
        return x + self.b(F.silu(self.n(self.a(x))))


class NoteNet(nn.Module):
    def __init__(self, c=16, d=96):
        super().__init__()
        self.stem = nn.Sequential(
            _conv(5, c), _conv(c, c * 2, stride=(1, 2)), _conv(c * 2, c * 2),
            _conv(c * 2, c * 3, stride=(1, 2)), _conv(c * 3, c * 3, dil=(2, 1), pad=(2, 1)),
            _conv(c * 3, d, k=(3, STRIP_WID // 4), pad=(1, 0)))
        self.body = nn.Sequential(*[Res1d(d, k) for k in (1, 2, 4, 8, 1)])
        self.head = nn.Conv1d(d, OUT, 1)
        nn.init.constant_(self.head.bias[:KINDS], -4.0)
        y = torch.linspace(-1, 1, STRIP_LEN)[None, None, :, None].expand(1, 1, STRIP_LEN, STRIP_WID)
        x = torch.linspace(-1, 1, STRIP_WID)[None, None, None, :].expand(1, 1, STRIP_LEN, STRIP_WID)
        self.register_buffer("coord", torch.cat([y, x], 1).clone(), persistent=False)

    def forward(self, x):
        """x: (N, 3, L, W) in [0,1] -> (N, OUT, L)."""
        x = torch.cat([x - 0.5, self.coord.expand(x.shape[0], -1, -1, -1).to(x.dtype)], 1)
        return self.head(self.body(self.stem(x).squeeze(-1)))


def decode(out, thresh=0.4, min_sep=4):
    """(4, OUT, L) numpy logits -> per lane [(kind, t, score)], body prob (4, L)."""
    heat = 1 / (1 + np.exp(-np.clip(out[:, :KINDS], -30, 30)))
    off = out[:, KINDS:2 * KINDS]
    body = 1 / (1 + np.exp(-np.clip(out[:, -1], -30, 30)))
    pad = np.pad(heat, ((0, 0), (0, 0), (1, 1)))
    peak = (heat > thresh) & (heat >= pad[..., :-2]) & (heat > pad[..., 2:])
    res = [[] for _ in range(len(out))]
    for lane, kind, i in zip(*np.nonzero(peak)):
        lo, hi = max(0, i - 1), min(heat.shape[-1], i + 2)
        w = heat[lane, kind, lo:hi]
        pos = ((np.arange(lo, hi) + 0.5 + off[lane, kind, lo:hi]) * w).sum() / w.sum()
        res[lane].append((int(kind), float(T_MIN + pos * BIN_T), float(heat[lane, kind, i])))
    for lane, r in enumerate(res):  # suppress duplicates of the same object
        r.sort(key=lambda p: -p[2])
        keep = []
        for p in r:
            if all(abs(p[1] - q[1]) > min_sep * BIN_T for q in keep):
                keep.append(p)
        res[lane] = sorted(keep, key=lambda p: -p[1])
    return res, body


class Detector:
    def __init__(self, weights=WEIGHTS, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.half = self.device == "cuda"
        net = NoteNet()
        net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        net = net.eval().to(self.device)
        self.net = net.half() if self.half else net
        if self.half:
            self.net = self.net.to(memory_format=torch.channels_last)
            torch.backends.cudnn.benchmark = True
        for _ in range(20):
            self(np.zeros((4, STRIP_LEN, STRIP_WID, 3), np.uint8))

    @torch.inference_mode()
    def __call__(self, strips):
        x = torch.from_numpy(strips).to(self.device).permute(0, 3, 1, 2)
        x = (x.half() if self.half else x.float()) / 255
        return decode(self.net(x).float().cpu().numpy())
