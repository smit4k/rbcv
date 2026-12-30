# Plan: make the bot work with any note colors

Goal: people keep their own RoBeats note colors, with nothing to change or enter.

**Start after** the live test with the default blue and red passes, including holds.
If that test shows holds need a retrain, combine it with step 3.

## Background

- The model sees full color; there is no grayscale conversion. Keep it that way:
  red and blue can turn into similar dark grays, which are hard to see on black.
- Training already randomizes colors (`minimalist_style` and the general style in
  `robeats_cv/data.py`), but mostly bright ones. Dark, gray, white and pastel notes
  are the likely gaps.
- Only the default blue and red have been checked on real footage (taps only):
  58 notes, each found in 99.4% of its frames on average, about 3 ms position scatter.

## Steps

| Step | What happens | Time |
|---|---|---|
| 1. Baseline | Add a color test to `simulate.py` with about 10 setups: default, pastel, white, gray, dark, all lanes the same, notes matching the lanes or buttons, etc. Score the current model on each. | ~10 min |
| 2. Widen training | Add the weak color groups to `data.py`, keeping plenty of blue and red. | ~5 min |
| 3. Retrain | `python -m robeats_cv.train --frames 25000 --epochs 10 --out <new file>`, so the working `weights.pt` stays safe. | ~13 min (measured, RTX 3080) |
| 4. Compare | Run the color test and the normal benchmark on both models. | ~10 min |
| 5. Real footage | Record about 30 s of Preview in each of 3-4 color setups, including a song with holds. Check each with `python -m robeats_cv.replay <video>`. | ~15 min, mostly the user |
| 6. Live check | The bot plays Preview in two non-default color setups. | ~10 min |
| 7. Dark-note warning | Warn at startup when notes are too dark to see reliably, using the darkest color that passed as the cutoff. | ~5 min |

Total: about 1 to 1.5 hours, with the user needed for about 25 minutes (steps 5 and 6).
Allow up to 2 hours if a second retrain is needed. Only the training time is measured.

## Done when

- Every readable color setup gets a full combo in the simulator.
- Blue and red score no worse than before.
- On real footage, each color setup comes close to the 99.4% result above.
- Both live color checks finish with no misses.

If the new model does worse on blue and red, keep the old weights and adjust the
color mix before retraining.
