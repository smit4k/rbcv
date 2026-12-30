# robeats-cv

Plays RoBeats from the screen alone: a small neural network finds the notes, a
tracker turns them into hit times, and a precise scheduler presses the keys.
It reads pixels and sends ordinary key presses; it does not touch the game process.

## Status

| Test | Result |
|---|---|
| Closed-loop simulator (rendered frames, ported judge) | see `python -m robeats_cv.simulate` |
| Real-time on this PC (real screen capture and key presses, practice window) | 144/144 Perfect, also with the control window over the lanes |
| Live RoBeats, Preview, Minimalist stage, easy song, 60 s | 49 of 51 presses clean, 1 Miss, 1 Great, both on holds |
| Live RoBeats in Preview, 73 s of a dense song, joined midway | 638 of 638 key actions Perfect, incl. 120 hold releases |
| Live RoBeats, one full song (scored match, 1,153 presses) | **1 Miss** (the game did not register one key press) and 3 Greats seen; not a full combo |
| Debug overlay on, practice window, 165 and 60 fps | 144/144 Perfect each |

The simulator draws notes with the same renderer used for training, so its score
shows that the pipeline works, not that the live game will score the same.

## How it works

1. **Capture** (`capture.py`) - Desktop Duplication frames with OS present timestamps.
2. **Lane strips** (`geometry.py`) - each lane is warped so that position is linear in time.
3. **Detector** (`detector.py`) - 411k-parameter CNN; finds taps, hold heads and hold tails. Runs on ONNX
   Runtime, on whichever device is fastest here.
4. **Player** (`player.py`) - fits one arrival time per note from every sighting, and
   measures note speed and input latency by itself while playing.
5. **Keys** (`live.py`, `keys.py`) - a dedicated thread fires at the planned time.

Timing rules come from the developer's open-source engine
([spotco/RobeatsCustomServerTemplate](https://github.com/spotco/RobeatsCustomServerTemplate)):
taps are Perfect from 40 ms early to 20 ms late, holds from 20 ms early to 40 ms late,
and pressing with no note in range is a Miss. The live game may use different windows.

## Use

```
uv sync
uv run pytest                                                   # logic tests, no GPU
uv run python -m robeats_cv.simulate                            # closed-loop benchmark
uv run python -m robeats_cv.simwindow songs/MondayNightMonstersHard.lua --bot
uv run python -m robeats_cv.app                                 # control window (user version)
uv run python -m robeats_cv.app --dev                           # control window with training (dev version)
uv run python -m robeats_cv.retrain                             # the Train button, from a terminal
uv run python -m robeats_cv.replay recordings/real1.mkv --video clip.mp4 --start 5 --seconds 10
uv run python -m robeats_cv.live --dry                          # watch only, no key presses
uv run python -m robeats_cv.live                                # play; F8 stops
```

There are two versions of the same program:

- **User** (`rbcv.cmd`): play only. Runs are not recorded.
- **Dev** (`rbcvdev.cmd`): also records runs and can train on them.

The control window (`app.py`) starts and stops the bot, shows
what it sees and sets keys and timing. F8 starts and stops from inside the game. The bot runs in its
own process (`worker.py`), and the window hides itself from screen capture while the bot is active, so
it also will not appear in screenshots then. It uses Dear ImGui through imgui-bundle, because pyimgui
has no build for Python 3.14.

**Debug overlay** (a checkbox in the window, `overlay.py`) shows what the bot sees and plans:

- A box and name tag on each note, such as `TAP #42 0.91`: type, number and confidence, with a bar for the
  confidence. Green = tap, purple = hold, orange = hold end. Dashed = unsure; grey and dashed = seen but not followed.
- Purple fill where the model sees the body of a hold, and dots at the places a note was seen before.
- A ring that closes on the button when the key is due, the time left under it, and a flash when it is pressed.
- A few live numbers, including whether vision runs on ONNX or PyTorch. CPU and GPU load are for the whole PC (`device.py`), read once a second outside the bot's process.

Clicks go through it, and like the window it cannot be captured or screenshotted. To get a video with the
overlay on it, use `replay --video` on a recording (an `.mkv` with its `.npy` of frame times). The key
presses in it are the ones the bot would make, not ones that were sent.

The camera and note shapes were measured on the Minimalist (Dark Mode) stage; use that stage.

`live` defaults to the lane keys A S K L (`--keys` changes them) and only sends keys
while the game window is in front.

**Hit variance** (a slider in the window, `--variance` for `live`) moves every press and hold release by a
random amount, up to 10 ms early or late by default; 0 turns it off. Small shifts are more common than
large ones. Perfect allows about 30 ms either way, so high values will cost some Perfects. The simulator
and the practice window run without it.

## Devices

Playing needs neither PyTorch nor an NVIDIA card: the install is about 350 MB, and the model runs on any
graphics card through DirectML, or on the processor. **Run model on** lists what the PC has; Automatic
measures every device at start and uses the fastest. The window shows which one is in use. Whole vision step on real frames, paced at 165 fps:

| Device | median | p99 | |
|---|---|---|---|
| RTX 3080 | 2.1 ms | 3.9 ms | fits 165 fps (6.1 ms) |
| Ryzen 7 7700X, 4 threads | 4.0 ms | 7.1 ms | fits 60 fps; 9 % of frames too slow for 165 |
| Graphics built into that Ryzen | 10.2 ms | 10.5 ms | fits 60 fps only |
| RTX 3080 with PyTorch (before) | 3.0 ms | 4.2 ms | |

Not tried on a separate AMD or Intel graphics card. If vision cannot keep up, the window says so.

The dev version can also play with PyTorch (**Vision runtime**), to compare the two; ONNX is the default and the
user version always uses it.

`weights.pt` is the trained model and `weights.onnx` the copy that plays. Training writes both; after
changing `weights.pt` by hand, run `python -m robeats_cv.model`.

## Training on your own runs (dev version)

Training needs PyTorch and an NVIDIA card. The dev window offers the download (about 3 GB), or run
`uv sync --extra train`.

The dev window saves every run to `recordings/live` (untick **Record new runs** to stop), shows how many there
are, and trains on them with **Train on my runs** once there are 60 seconds of usable play. Runs saved
before this existed count as recorded but have no training images.

1. **Labels** (`runs.py`) are made automatically. Notes move at constant speed, so a note followed down the
   lane has a known position in every image, even where the model missed it. Anything unclear is left out,
   and so is any run where the model did not see at least 85 % of the notes it followed.
2. **Training** (`retrain.py`) starts from scratch on 200,000 generated lane images plus yours. The last
   quarter of every run is kept aside for testing. The bot cannot play meanwhile.
3. **The new model is kept only if it is better**: fewer mistakes on the part kept aside (or equally few and
   more exact), and no worse in a simulator check. **Swap back to the previous model** undoes it.

Limits: the current model makes the labels, so training improves what it already sees fairly well. It
cannot teach a stage where the bot sees almost nothing; that needs new generated images (`data.py`).
Details of the last training are in `training.log`.

`python -m robeats_cv.train` retrains on generated images only (about 14 minutes and 3 GB of VRAM on an
RTX 3080) and replaces the model without any comparison.

## Fair use

Automated play may break Roblox's or RoBeats' rules and can put an account at risk.
Use the unscored Preview mode or a private server, not Compete Mode, whose scores feed
the leaderboards.
