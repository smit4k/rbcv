# Plan: play with ONNX Runtime, train with PyTorch

Goal: people who only play do not need PyTorch, and the bot runs fast on AMD and Intel graphics too.

**Start after** a full song has been checked in the real game, and before sharing the app.

## Why

Measured on 2026-12-29 (Ryzen 7 7700X, RTX 3080):

| | |
|---|---|
| Whole `.venv` | 4.5 GB, of which PyTorch is 4.2 GB |
| `onnxruntime-directml` 1.24.4, Python 3.14, Windows | 25.6 MB download |
| `onnxruntime` 1.32.0 (CPU), Python 3.14, Windows | 17.1 MB download |
| Model | 411,191 parameters, 1.67 MB |
| Vision on the RTX 3080 with PyTorch | about 3 ms per frame |
| Network alone on the CPU with PyTorch, 4 threads | 8.1 ms median, 10.1 ms p99 |
| Same, 8 threads | 6.6 ms median, 10.1 ms p99 |

The current PyTorch build is fast only on NVIDIA cards. On the CPU it fits 60 fps (16.7 ms per frame),
but cannot use every frame at 165 fps (6.1 ms).

Not measured yet: ONNX Runtime's speed, and the installed size without PyTorch (expected under 500 MB).

## Steps

1. **Export:** training saves an `.onnx` file next to `weights.pt`. Input is 4 lane strips, 256 x 24.
2. **Detector:** in `robeats_cv/model.py`, run the network with ONNX Runtime. Use DirectML, and fall back
   to the CPU. Keep `decode` as it is, and move it and `Detector` to where they do not import PyTorch.
3. **Compare** both versions, see below.
4. **Dependencies:** make PyTorch an optional extra for training in `pyproject.toml`. Check that playing
   works in a fresh environment without it.
5. **App:** show which device is in use, and warn if it is too slow for the game's frame rate. The
   Training page offers PyTorch as an optional download.

## Done when

- On the recordings, both versions find the same notes, with positions that differ by far less than the
  detector's own scatter (about 3 ms).
- The simulator results are no worse.
- Speed on the RTX 3080 is about the same as now, or at least fits a 165 fps frame at p99.
- The bot plays without PyTorch installed.
- It has been tried on an AMD or Intel graphics chip, or the README says that it has not.

## Risks

- DirectML releases lag behind regular ONNX Runtime (1.24.4 against 1.32.0).
- DirectML may be slower than CUDA on a network this small. If so, keep PyTorch as an option for NVIDIA.
- Keep the PyTorch detector until every check above has passed.

## Result (2026-12-29)

All steps are done. On 1,625 real frames the ONNX version found exactly the same 8,211 notes as PyTorch at
full precision (largest position difference 0.0002 ms). The simulator result is unchanged (2,319 of 2,319
Perfect). On the RTX 3080 the vision step takes 2.1 ms (p99 3.9 ms) instead of 3.0 ms. A play-only install
is 348 MB. It ran on the AMD graphics built into the Ryzen, but no separate AMD or Intel card was tried.
The PyTorch detector is kept as `TorchDetector` in `model.py`, for checking the exported copy.
