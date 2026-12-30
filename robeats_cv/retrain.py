"""Train on recorded runs, and keep the new model only if it is really better.

    python -m robeats_cv.retrain            # the Train button runs this
    python -m robeats_cv.retrain --undo     # swap back to the previous model

"Better" needs both: fewer mistakes on the last quarter of every run, which is never
trained on, and no more mistakes than the current model in the simulator.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .runs import MAX_PTS, MIN_SECONDS, RUNS, load, seconds

# PyTorch is only imported where it is needed: the control window imports this module too.
WEIGHTS = Path(__file__).with_name("weights.pt")
NEW, OLD = WEIGHTS.with_name("weights_new.pt"), WEIGHTS.with_name("weights_old.pt")
KINDS_OF_FILE = ".pt", ".onnx"  # PyTorch's own, and the copy the bot plays with
_loaded = {}  # models kept by each simulator worker
MAX_REAL = 60000  # lane images; keeps memory use bounded however many runs there are


def say(step, part=0.0, **kw):
    """One progress line for the control window."""
    print("@" + json.dumps(dict(step=step, part=round(float(part), 4), **kw)), flush=True)


def undo():
    """Swap the current and the previous model."""
    for kind in KINDS_OF_FILE:
        now, old, swap = (p.with_suffix(kind) for p in (WEIGHTS, OLD, WEIGHTS.with_name("weights_swap.pt")))
        shutil.copy2(now, swap)  # the model exists at every moment, even if this is interrupted
        os.replace(old, now)
        os.replace(swap, old)


def discard_new():
    for kind in KINDS_OF_FILE:
        NEW.with_suffix(kind).unlink(missing_ok=True)


def pad(pts, n):
    out = np.full((len(pts), n, 2), -1, np.float32)
    out[:, :pts.shape[1]] = pts
    return out


def join(parts, limit=None, seed=0):
    s, p, b = (np.concatenate(x) for x in zip(*parts))
    if limit and len(s) > limit:
        i = np.random.default_rng(seed).permutation(len(s))[:limit]
        s, p, b = s[i], p[i], b[i]
    return s, p, b


def real_score(weights, test):
    from .detector import Detector
    from .train import evaluate
    det, strips = Detector(weights), test[0]
    full = np.concatenate([strips, strips[:-len(strips) % 4]])  # the model takes four at a time
    found = [r for i in range(0, len(full), 4) for r in det(full[i:i + 4])[0]][:len(strips)]
    m = evaluate(found, test[1])
    return m["errors"], m["mae_ms"]


def _sim_job(job):
    import cv2

    from .detector import Detector
    from .engine import MISS, OKAY, PERFECT
    from .simulate import run
    weights, kw = job
    cv2.setNumThreads(2)
    if weights not in _loaded:
        _loaded[weights] = Detector(weights)
    r = run(_loaded[weights], **kw)
    return r[MISS] + r[OKAY], r[PERFECT], r["total"]


def sim_scores(weights, progress=None, workers=4):
    """[(mistakes, Perfects, notes)] per model.  The songs run side by side, which does not change the results."""
    from .simulate import suite_cases
    songs = [kw for _, kw in suite_cases(quick=True)]
    jobs = [(str(w), kw) for kw in songs for w in weights]
    out = []
    with ProcessPoolExecutor(workers) as ex:
        for r in ex.map(_sim_job, jobs):
            out.append(r)
            if progress:
                progress(len(out) / len(jobs))
    return [tuple(int(sum(v)) for v in zip(*out[i::len(weights)])) for i in range(len(weights))]


def better(real_old, real_new, sim_old, sim_new):
    """real = (mistakes, position error in ms); sim = (mistakes, Perfects, notes).  -> (keep?, reason)"""
    if sim_new[0] > sim_old[0] or sim_new[1] < sim_old[1] - 0.001 * sim_old[2]:
        return False, "it did worse in the simulator"
    if real_new[0] < real_old[0]:
        return True, "fewer mistakes on your runs"
    if real_new[0] == real_old[0] and real_new[1] < 0.95 * real_old[1]:
        return True, "more exact note positions on your runs"
    return False, "it was no better on your runs"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", type=Path, default=RUNS)
    ap.add_argument("--frames", type=int, default=50000)
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--undo", action="store_true")
    a = ap.parse_args()
    if a.undo:
        undo()
        return print("Swapped back to the previous model.")

    import torch

    from .data import generate
    from .detector import Detector
    from .train import fit
    files = [f for f in sorted(a.runs.glob("run_*.npz")) if seconds(f) >= MIN_SECONDS]
    if not files:
        return say("failed", error="There are no runs that can be trained on yet.")
    say("Reading your runs")
    det, train, test = Detector(), [], []
    for i, f in enumerate(files):
        parts = load(f, det)
        if parts:
            train.append(parts[0])
            test.append(parts[1])
            print(f"{f.name}: {len(parts[0][0])} lane images to train on, {len(parts[1][0])} to test on", flush=True)
        else:
            print(f"{f.name}: skipped, the notes were not seen clearly enough", flush=True)
        say("Reading your runs", (i + 1) / len(files))
    del det
    if not train:
        return say("failed", error="The bot did not see the notes in these runs clearly enough to learn from them.")
    used, train, test = len(train), join(train, MAX_REAL), join(test)
    if len(train[0]) < 500 or len(test[0]) < 100:
        return say("failed", error="Too little of these runs was clear enough to train on. Record a longer one.")

    say("Making practice images")
    s, p, b = generate(a.frames, seed=1)
    vs, vp, _ = generate(800, seed=999)
    n = max(MAX_PTS, p.shape[1])
    real = train[0], pad(train[1], n), train[2].astype(b.dtype)
    try:
        fit(s, pad(p, n), b, (vs, vp), NEW, real, a.epochs, progress=lambda q: say("Training", q))
        del s, p, b, real, train
        gc.collect()
        torch.cuda.empty_cache()
        say("Comparing old and new on your runs")
        real_old, real_new = real_score(WEIGHTS.with_suffix(".onnx"), test), real_score(NEW.with_suffix(".onnx"), test)
        say("Comparing old and new in the simulator")
        sim_old, sim_new = sim_scores([p.with_suffix(".onnx") for p in (WEIGHTS, NEW)], lambda q: say("Comparing old and new in the simulator", q))
        print("your runs (mistakes, ms):", real_old, "->", real_new, flush=True)
        print("simulator (mistakes, Perfects, notes):", sim_old, "->", sim_new, flush=True)
        keep, why = better(real_old, real_new, sim_old, sim_new)
        if keep:
            for kind in KINDS_OF_FILE:
                shutil.copy2(WEIGHTS.with_suffix(kind), OLD.with_suffix(kind))
                os.replace(NEW.with_suffix(kind), WEIGHTS.with_suffix(kind))
        say("done", 1, kept=keep, why=why, runs=used, notes_tested=int((test[1][..., 0] >= 0).sum()),
            real=[int(real_old[0]), int(real_new[0])], sim=[int(sim_old[0]), int(sim_new[0])])
    finally:
        discard_new()


if __name__ == "__main__":
    main()
