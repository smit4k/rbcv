# Plan: the app window and Debug Overlay

A small Windows app around the bot, in the look of Noir Macro. This is the target design. A simpler
control window (Dear ImGui) and a Debug Overlay already exist in `robeats_cv/app.py`, `worker.py` and `overlay.py`.
Start after the bot has passed its live tests in RoBeats. The project is called rbcv, and the window title and logo say "RBCV".

## Look

Follow Noir Macro's own guide: `C:\Users\SMIT\Projects\noirmacro\UI.md`. Colors and fonts are in
its `src/theme.rs`, a screenshot in `assets/readme/app.png`. In short:

- Dark, flat and quiet: pages `#0b0b0c`, panels `#101012`, 1 px borders `#1d1d20`.
- Geist for the interface, Geist Mono for the log. Text is 11 to 14 px.
- Gray by default. Color only marks a state or result.
- Only Start (green) and Stop (red) are filled buttons.

## Layout

- **Sidebar:** live view of the lanes with detected notes outlined; vision time, latency, frame
  rate and model version; Start, or Pause and Stop while playing.
- **Top bar:** Matches, Training, and an icon for Settings.
- **Status bar:** Playing / Paused / Idle, match number, Roblox window size.

### Matches

- One row per song: time, name, full combo or number of misses, accuracy.
- The current match is open, with Perfect / Great / Okay / Miss counts and a log line for
  everything that was not Perfect.
- Buttons: Open clips, Clear.

### Training

- **New clips:** how many are saved and why (note not seen, seen late or unsure, Perfect hits for
  balance), with a button to train the next version.
- **Versions:** each with its score on real clips and in the simulator, which one is in use, and a
  button to go back to an older one.

Training is separate from playing and never runs during a match. Clips come only from the bot's own
matches. A new version replaces the old one only if it scores better on real clips it was not
trained on, and does no worse in the simulator.

### Settings

| Group | Setting | Default |
|---|---|---|
| Playing | Lane keys | A S K L |
| Playing | Timing (press earlier or later) | 0 ms |
| Playing | Note colors: check that they are bright enough to see (see `COLOR_PLAN.md`) | |
| Training | Save clips | On |
| Training | Space for clips, oldest deleted first | 5 GB |
| Training | Train when closing | Off |
| Overlay | Debug Overlay: "Draws what the bot sees over the lanes" | Off |
| Hotkeys | Start / Pause / Stop | F1 / F2 / F3 |

## Debug Overlay

The only overlay. There is no score overlay, and no panel of numbers on the game.

- A box around each note, with its type (tap or hold), confidence and time until it is hit.
- Green when the bot is sure, yellow when it is not.
- The hit line and the lane keys.
- Clicks go through to the game.

Technical notes:

- **The bot must not see its own boxes.** It reads the screen, and a banner over the lanes has already
  caused false detections. Hide the window from capture with `SetWindowDisplayAffinity` and
  `WDA_EXCLUDEFROMCAPTURE`, and test that this works with our Desktop Duplication capture (dxcam).
- This also hides it from screenshots and most recorders. A way to save a video with the boxes drawn
  in is a possible extra.
- The model gives position, type and confidence, but no size. Work out boxes from the known note size
  and the camera (`robeats_cv/geometry.py`).
- Draw each box where the note will be when the frame is shown, or it trails behind.
- Accuracy with the overlay on must match accuracy with it off.

## How to build it

Python with PySide6, in this project. Noir's parts are Rust (GPUI) and cannot be reused, so copy their
look by hand: colors, Geist (from Noir's `assets/fonts/`, keep its license file `OFL.txt`), spacing,
switches, sliders, choices and keycaps. Put all colors and fonts in one theme file.

- The window runs in its own process, apart from the bot, so that drawing never delays a key press.
- Get the layout right first. Animations (buttons that shrink when pressed, the highlight that glides
  between tabs and options) come last.

1. **Read results from the game:** Perfect / Great / Okay / Miss, and the song name. The bot cannot do
   this yet. Match results and clip saving depend on it, so it comes first.
2. **Connect:** run the bot as a separate process that takes start, pause, stop and settings, and
   sends back live detections and stats.
3. **Window:** sidebar, Matches, Settings and hotkeys.
4. **Debug Overlay.**
5. **Clips and training:** save clips, the training command with its better-or-keep check, and the
   Training page.
6. **Animations.**

## Open points

- F1 to F3 are also Noir's hotkeys, so they clash when both apps are open. The bot now stops with F8.
- Can Preview play a chosen song? The bot stays out of Compete Mode, as its scores feed the
  leaderboards and automated play may put the account at risk.

## Done when

- The bot can be started, paused and stopped from the window and by hotkey.
- Results in Matches agree with what the game shows.
- The Debug Overlay does not change detections or accuracy.
- A version that scores worse never replaces the one in use.
