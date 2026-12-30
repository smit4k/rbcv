"""Train the note detector on synthetic strips (a few minutes on an RTX 3080)."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .data import generate
from .geometry import BIN_T, STRIP_LEN, T_MIN
from .model import WEIGHTS, NoteNet, export
from .detector import KINDS, decode


def targets(pts):
    """(N, P, 2) [kind, t] -> heat (N,K,L), offset (N,K,L), offset mask."""
    pos = (pts[..., 1] - T_MIN) / BIN_T - 0.5
    grid = torch.arange(STRIP_LEN, device=pts.device).float()
    heat, off, mask = [], [], []
    for k in range(KINDS):
        d = pos[..., None] - grid  # N,P,L
        d = torch.where((pts[..., 0] == k)[..., None], d, torch.full_like(d, 1e4))
        i = d.abs().argmin(1, keepdim=True)
        d = d.gather(1, i).squeeze(1)
        heat.append(torch.exp(-d ** 2 / (2 * 1.2 ** 2)))
        mask.append(d.abs() < 2.5)
        off.append(d.clamp(-3, 3))
    return torch.stack(heat, 1), torch.stack(off, 1), torch.stack(mask, 1)


def loss_fn(out, pts, body):
    heat, off, mask = targets(pts)
    p = out[:, :KINDS]
    prob = p.sigmoid()
    bce = F.binary_cross_entropy_with_logits(p, heat, reduction="none")
    lh = (bce * (heat - prob).abs().pow(2)).sum() / mask.sum().clamp(min=1) * 5
    lo = ((out[:, KINDS:2 * KINDS] - off).abs() * mask).sum() / mask.sum().clamp(min=1)
    lb = F.binary_cross_entropy_with_logits(out[:, -1], body)
    return lh + lo + lb, lo


@torch.inference_mode()
def predict(net, strips):
    """Yields the notes found in each strip."""
    net.eval()
    for i in range(0, len(strips), 512):
        x = strips[i:i + 512].cuda().permute(0, 3, 1, 2).float() / 255
        with torch.autocast("cuda"):
            out = net(x)
        yield from decode(out.float().cpu().numpy())[0]


def evaluate(found, pts, tol=0.02):
    """Recall / precision / position error, for notes clear of the strip ends."""
    tp = fn = fp = 0
    err = []
    for r, g in zip(found, pts):
        g = [q for q in g if q[0] >= 0]
        used = set()
        for k, t, _ in r:
            c = [(abs(q[1] - t), j) for j, q in enumerate(g) if q[0] == k and j not in used]
            if c and min(c)[0] < tol:
                used.add(min(c)[1])
                err.append(t - g[min(c)[1]][1])
                tp += 0.3 < t < 1.02
            else:
                fp += 0.3 < t < 1.02
        fn += sum(1 for j, q in enumerate(g) if j not in used and 0.3 < q[1] < 1.02)
    err = np.array(err or [np.nan])
    return dict(errors=fn + fp, recall=tp / max(1, tp + fn), precision=tp / max(1, tp + fp),
                mae_ms=float(np.abs(err).mean() * 1500), p99_ms=float(np.percentile(np.abs(err), 99) * 1500))


def fit(s, p, b, valid, out, real=None, epochs=14, batch=256, progress=None):
    """Train from scratch on synthetic strips plus, optionally, strips from recorded runs."""
    t0 = time.time()
    pool = torch.arange(len(s), device="cuda")
    if real is not None and len(real[0]):
        # Recorded strips are few and alike, so each is shown up to 4 times but never dominates.
        times = max(1, min(4, round(0.25 * len(s) / len(real[0]))))
        pool = torch.cat([pool, torch.arange(len(s), len(s) + len(real[0]), device="cuda").repeat(times)])
        s, p, b = (np.concatenate(x) for x in zip((s, p, b), real))
    s, p, b = (torch.from_numpy(x).cuda() for x in (s, p, b))
    vs, vp = torch.from_numpy(valid[0]), valid[1]
    net = NoteNet().cuda().to(memory_format=torch.channels_last)
    ema = torch.optim.swa_utils.AveragedModel(net, avg_fn=lambda e, m, n: e + (m - e) * max(0.002, 9.0 / (10.0 + n)),
                                              use_buffers=True)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-2)
    n = len(pool) // batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=epochs * n, pct_start=0.1)
    scaler = torch.amp.GradScaler()
    for ep in range(epochs):
        net.train()
        perm = pool[torch.randperm(len(pool), device="cuda")]
        tot = lo_ = 0.0
        for i in range(n):
            idx = perm[i * batch:(i + 1) * batch]
            x = s[idx].permute(0, 3, 1, 2).float() / 255
            if torch.rand(()) < 0.5:
                x = x[:, torch.randperm(3, device="cuda")]  # colour-blind on purpose
            with torch.autocast("cuda"):
                pred = net(x.to(memory_format=torch.channels_last))
            loss, lo = loss_fn(pred.float(), p[idx], b[idx].float())
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            ema.update_parameters(net)
            tot += loss.detach()
            lo_ += lo.detach()
            if progress and i % 50 == 0:
                progress((ep + i / n) / epochs)
        m = evaluate(predict(ema.module, vs), vp)
        print(f"epoch {ep + 1:2d} loss {tot / n:.4f} offset {lo_ / n:.3f} bins | "
              + " ".join(f"{k} {v:.4f}" for k, v in m.items()) + f" | {time.time() - t0:.0f}s", flush=True)
        torch.save({k: v.cpu() for k, v in ema.module.state_dict().items()}, out)
    export(out, Path(out).with_suffix(".onnx"))
    print("params", sum(q.numel() for q in net.parameters()), "peak VRAM GB",
          round(torch.cuda.max_memory_allocated() / 1e9, 2), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=50000)
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--out", default=str(WEIGHTS))
    a = ap.parse_args()
    t0 = time.time()
    s, p, b = generate(a.frames, seed=1)
    vs, vp, _ = generate(800, seed=999)
    print(f"generated {len(s)} strips in {time.time() - t0:.0f}s ({s.nbytes / 1e9:.1f} GB)", flush=True)
    fit(s, p, b, (vs, vp), a.out, epochs=a.epochs, batch=a.batch)


if __name__ == "__main__":
    main()
