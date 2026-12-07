# Per-frame classifier (#46, #47)

Machine: [HARDWARE.md](HARDWARE.md), CPU only. One person, 150 takes; split
by take (docs/TRAINING.md, Split). Model: `mlp_v2`.

## Setup

MLP 170 → 256 → 128 → 13 (BatchNorm, ReLU, Dropout 0.2; ~79k parameters).
Class-weighted cross-entropy, Adam lr 1e-3, batch 256, early stopping on val
loss (patience 5, max 100 epochs).

```
uv run python -m signstream.train.cv --name mlp_v2      # 4 folds x seeds 0, 1, 2
uv run python -m signstream.train.final --name mlp_v2   # train split, early stop on val, test once
uv run python -m signstream.train.tau --name mlp_v2     # activation τ on val streams, test once
uv run python -m signstream.train.export --name mlp_v2  # -> models/classifier.onnx with τ
uv run python -m signstream.train.swap_rate
```

Results land in `runs/<name>/` (local, not versioned).

## Data

150 takes, 78,388 frames after cleaning: the automatic hand filter, the
reviewed images, and frames dropped for a landmark jump (> 0.2 of the hand box
between frames), motion blur, sitting inside another sign's cluster (10
nearest frames of other takes) or, in idle, a chimera-like pose. Idle holds
deliberate near-sign poses: two parallel fingers (unlimited_void crosses them),
stacked fists with the right one on top (mahoraga: left on top), yuta with the
hands swapped.

## Cross-validation (4 folds by take, 3 seeds = 12 runs)

Accuracy 99.13% ± 0.90%, idle precision 0.998 ± 0.005; lowest recall idle
0.968, unlimited_void 0.987.

## Test (run once, seed 0, best epoch 10)

| Frames | Count | Accuracy | Idle precision |
|---|---|---|---|
| Cleaned | 15,386 | 98.72% | 1.000 |
| Raw (no hands → idle, as in realtime) | 18,000 | 89.77% | 0.775 |

Cleaned: every error is an idle frame called a sign, 149 unlimited_void and
46 divine_dogs (idle recall 0.947); no sign frame is wrong. Raw: divine_dogs
recall 0.468 (the detector finds one hand when the hands overlap, and a
one-hand frame looks like idle), mahito_upper 0.85. A detection limit, not a
classifier one: in realtime a sign fires only on frames where its hands are found.

## Hand-slot swap rate (raw frames)

Swaps among consecutive two-hand frames: at most 1.01% (mahoraga val), then
idle ≤ 0.74%, nue 0.67%, divine_dogs ≤ 0.54%, ≤ 0.11% elsewhere.
unlimited_void: 0% of one-hand frames in the wrong slot. Wrist-x slots stay.

## Single-time activation (#34)

τ of the realtime activation (docs/TRAINING.md §8: mean of the last 10 frames,
fire when the top sign beats the second by more than τ, the same sign again
after 15 idle frames). No continuous recording: streams are spliced from raw
takes, 50 per split, each the split's 23 sign takes in random order, 1.5–3 s of
a sign take between 1–3 s of an idle take. Probabilities from this model, as
the C++ `Classifier`; the activation is a Python copy of `Activation`, tested
on the same cases. τ chosen on val (best Levenshtein, ties → lower τ), test run
once, then stored in the model, where the realtime app reads it.

- **Levenshtein:** 1 − edit distance(fired signs, true signs) / signs (Köpüklü et al.).
- **Reaction:** sign start to fired, correct fires.
- **Idle fires:** fires on the 7 whole idle takes of the split (2.3 min).
- **Whole takes:** sign takes (20 s each) that fire their sign exactly once.

| τ (val) | Levenshtein | Missed / wrong / extra | Reaction p50 / p95 | Idle fires | Whole takes |
|---|---|---|---|---|---|
| 0.5 | 0.803 | 54 / 33 / 82 | 0.17 / 0.23 s | 7 | 19 / 23 |
| 0.6 | 0.816 | 57 / 22 / 78 | 0.20 / 0.27 s | 6 | 19 / 23 |
| 0.7 | 0.818 | 65 / 21 / 78 | 0.23 / 0.27 s | 6 | 21 / 23 |
| 0.8 | 0.823 | 74 / 13 / 76 | 0.27 / 0.30 s | 6 | 21 / 23 |
| **0.9** | **0.836** | 81 / 12 / 63 | 0.30 / 0.34 s | 5 | 21 / 23 |

**Test, τ = 0.9:** Levenshtein **0.856**; 1,055 signs fired, 69 missed, 26
wrong, 60 extra; reaction 0.30 / 0.58 s; 4 idle fires in 2.3 min; whole takes
20 / 23. τ = 0.9 is the top of the grid.

Limits: splices jump straight into a held sign, so reaction is the window, not
forming the sign. Live webcam runs are the real check.

## Limits

One person, one setting: cross-validation by take cannot measure other
lighting, distance, clothes or people. The real check is live webcam runs of
the realtime app. No sign of over- or underfitting, so no augmentation and no
temporal model for now.
