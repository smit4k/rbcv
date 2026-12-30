"""The note detector network (PyTorch, for training): a small CNN that outputs a 1-D timeline per lane.

Playing uses the exported copy through ``detector.py`` and never imports this file.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .detector import KINDS, decode, devices
from .geometry import STRIP_LEN, STRIP_WID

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


class Exported(nn.Module):
    """Takes the camera strips as they are, so the conversion runs on the graphics card too."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net(x.permute(0, 3, 1, 2).float() / 255)


def export(weights, out):
    """Write the ONNX copy that the bot plays with."""
    net = NoteNet()
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    # eval() on the wrapper: the exporter restores the mode it finds, and training mode changes the results.
    net = Exported(net).eval()
    x = torch.zeros(4, STRIP_LEN, STRIP_WID, 3, dtype=torch.uint8)
    part = Path(out).with_suffix(".part")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the classic exporter is deprecated, but needs one package less
        torch.onnx.export(net, (x,), str(part), dynamo=False, opset_version=17,
                          input_names=["strips"], output_names=["out"])
    part.replace(out)


def torch_devices():
    """The devices that this PyTorch can use, as [(name, kind, PyTorch's name for it)]."""
    cuda = torch.cuda.get_device_name() if torch.cuda.is_available() else None
    return [(name, kind, "cpu" if kind == "CPU" else "cuda") for name, kind, _ in devices() if kind == "CPU" or name == cuda]


class TorchDetector:
    """The same detector in PyTorch, to check the exported copy against and as a choice in the dev version."""

    runtime = "PyTorch"

    def __init__(self, weights=WEIGHTS, device=None):
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.half = device == "cuda"
        self.device = next((name for name, _, where in torch_devices() if where == device), device)  # for display
        self.where = device
        net = NoteNet()
        net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        net = net.eval().to(self.where)
        self.net = net.half() if self.half else net
        if self.half:
            self.net = self.net.to(memory_format=torch.channels_last)
            torch.backends.cudnn.benchmark = True
        for _ in range(20):
            self(np.zeros((4, STRIP_LEN, STRIP_WID, 3), np.uint8))

    @torch.inference_mode()
    def __call__(self, strips):
        x = torch.from_numpy(strips).to(self.where).permute(0, 3, 1, 2)
        x = (x.half() if self.half else x.float()) / 255
        return decode(self.net(x).float().cpu().numpy())


if __name__ == "__main__":
    export(WEIGHTS, WEIGHTS.with_suffix(".onnx"))
