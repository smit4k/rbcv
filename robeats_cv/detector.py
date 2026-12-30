"""Runs the trained note detector with ONNX Runtime, so playing does not need PyTorch.

Works on any graphics card through DirectML, or on the processor.  The fastest device
is found by measuring each one: a small built-in graphics chip can lose to the CPU.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .geometry import BIN_T, STRIP_LEN, STRIP_WID, T_MIN

KINDS = 3  # tap, hold head, hold tail
MODEL = Path(__file__).with_name("weights.onnx")
CPU = "CPUExecutionProvider"
CPU_THREADS = 4
CPU_PENALTY = 1.5  # the game needs the processor too, so the CPU has to win clearly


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


def devices():
    """[(name, kind, provider)] of everything the model can run on.  Names are unique."""
    import onnxruntime as ort
    out = []
    for d in ort.get_ep_devices():
        name = " ".join(d.device.metadata.get("Description", d.ep_name).split())
        same = sum(n == name or n.startswith(name + " #") for n, _, _ in out)
        name += f" #{same + 1}" if same else ""
        if d.ep_name == "DmlExecutionProvider":
            kind = "Integrated GPU" if d.device.metadata.get("Discrete") == "0" else "GPU"
            out.append((name, kind, (d.ep_name, {"device_id": d.ep_options["device_id"]})))
        elif d.ep_name == CPU:
            out.append((name, "CPU", CPU))
    return out or [("Processor", "CPU", CPU)]


class Detector:
    """``device`` picks one by its name, or part of it; otherwise the fastest is used."""

    runtime = "ONNX"

    def __init__(self, weights=MODEL, device=None):
        self.speeds, best, found = {}, None, devices()
        if device:
            found = [d for d in found if d[0] == device] or [d for d in found if device.lower() in d[0].lower()]
        for name, _, provider in found:
            try:
                s = self._session(weights, provider)
                ms = self._measure(s)
            except Exception as e:  # a broken driver must not stop the other devices
                print(f"{name} cannot run the model: {e}", flush=True)
                continue
            self.speeds[name] = ms
            cost = ms * (CPU_PENALTY if provider == CPU else 1)
            if best is None or cost < best[0]:
                best = cost, name, s
        if best is None:
            raise RuntimeError("No device can run the model" + (f" ({device})" if device else ""))
        _, self.device, self.s = best

    @staticmethod
    def _session(weights, provider):
        import onnxruntime as ort
        o = ort.SessionOptions()
        o.log_severity_level = 3
        if provider == CPU:
            o.intra_op_num_threads = CPU_THREADS
        else:  # DirectML requires both of these
            o.enable_mem_pattern = False
            o.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        s = ort.InferenceSession(str(weights), o, providers=[provider])
        want = provider if provider == CPU else provider[0]
        if s.get_providers()[0] != want:  # ONNX Runtime falls back to the CPU silently
            raise RuntimeError("the graphics driver refused it")
        return s

    @staticmethod
    def _measure(s):
        x, ms = np.zeros((4, STRIP_LEN, STRIP_WID, 3), np.uint8), []
        for _ in range(40):
            t = time.perf_counter()
            s.run(None, {"strips": x})
            ms.append((time.perf_counter() - t) * 1000)
        return float(np.median(ms[10:]))

    def raw(self, strips):
        """Network output for four lane strips (uint8, BGR)."""
        return self.s.run(None, {"strips": strips})[0]

    def __call__(self, strips):
        return decode(self.raw(strips))
