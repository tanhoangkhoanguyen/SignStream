# Per-frame classifier (#46, #47)

Machine: [HARDWARE.md](HARDWARE.md), CPU only. Data: one person, the first
75 takes (one sitting); split by take (docs/TRAINING.md, Split).

## Setup

MLP 170 → 256 → 128 → 13 (BatchNorm, ReLU, Dropout 0.2; ~79k parameters).
Class-weighted cross-entropy, Adam lr 1e-3, batch 256, early stopping on val
loss (patience 5, max 100 epochs).

```
uv run python -m signstream.train.cv --name mlp_baseline     # 4 folds x seeds 0, 1, 2: 3 min 35 s
uv run python -m signstream.train.final --name mlp_baseline  # train split, early stop on val, test once
uv run python -m signstream.train.swap_rate
```

Results land in `runs/<name>/` (local, not versioned).

## Cross-validation (4 folds by take, 3 seeds = 12 runs)

| | Mean ± std |
|---|---|
| Accuracy | 99.83% ± 0.23% |
| Idle precision | 1.000 ± 0.000 |
| Recall, idle | 0.992 ± 0.012 |
| Recall, divine_dogs | 0.997 ± 0.009 |
| Recall, other 11 labels | 1.000 ± 0.000 |

## Test (run once, seed 0, best epoch 6)

| Frames | Count | Accuracy | Idle precision |
|---|---|---|---|
| Cleaned | 8,647 | 99.95% | 1.000 |
| Raw (no hands → idle, as in realtime) | 9,000 | 96.30% | 0.848 |

Cleaned: 4 errors, all between malevolent_shrine, mahito_lower and coffin.
Raw: no idle frame is called a sign (idle recall 1.000), but divine_dogs recall
drops to 0.455: 321 of its frames are called idle. In that take the detector
finds only one hand in 326 of 600 frames (the hands overlap), and a one-hand
frame looks like idle. A detection limit, not a classifier one: in realtime,
divine_dogs fires only on the frames where both hands are found.

## Hand-slot swap rate (raw frames)

Swaps among consecutive two-hand frames: at most 1.11% (mahoraga train), then
nue 0.67%, divine_dogs ≤ 0.47%, idle ≤ 0.29%, 0% elsewhere. unlimited_void:
0% of one-hand frames in the wrong slot. Wrist-x slots stay.

## Single-time activation (#34)

τ of the realtime activation (docs/TRAINING.md §8: mean of the last 10 frames,
fire when the top sign beats the second by more than τ, the same sign again
after 15 idle frames). No continuous recording: streams are spliced from raw
takes, 50 per split, each the 12 signs in random order, 1.5–3 s of a sign take
between 1–3 s of an idle take. Probabilities from this model, as the C++
`Classifier`; the activation is a Python copy of `Activation`, tested on the
same cases. τ chosen on val (best Levenshtein, ties → lower τ), test run once:
`python -m signstream.train.tau --name mlp_baseline` (runs/<name>/activation.json).

- **Levenshtein:** 1 − edit distance(fired signs, true signs) / 12 (Köpüklü et al.).
- **Reaction:** sign start to fired, correct fires.
- **Idle fires:** fires on the 3 whole idle takes of the split (1 min).
- **Whole takes:** sign takes (20 s each) that fire their sign exactly once.

| τ (val) | Levenshtein | Missed / wrong / extra of 600 | Reaction p50 / p95 | Idle fires | Whole takes |
|---|---|---|---|---|---|
| 0.5 | 0.743 | 16 / 1 / 89 | 0.17 / 0.23 s | 4 | 11 / 12 |
| 0.6 | 0.755 | 16 / 1 / 89 | 0.20 / 0.23 s | 4 | 11 / 12 |
| 0.7 | 0.818 | 14 / 1 / 53 | 0.23 / 0.27 s | 2 | 11 / 12 |
| **0.8** | **0.857** | 14 / 0 / 34 | 0.27 / 0.27 s | 1 | 11 / 12 |
| 0.9 | 0.857 | 17 / 0 / 53 | 0.30 / 0.30 s | 1 | 12 / 12 |

**τ = 0.8:** ties 0.9 on val and is a little faster; the lower τ also suits a
live webcam, whose probabilities are less confident.

**Test, τ = 0.8:** Levenshtein **0.957**; 574 of 600 signs fired, 0 wrong, 0
extra; reaction 0.27 s (p50 and p95); 0 idle fires in 1 min; whole takes 12 / 12.
All 26 missed signs are divine_dogs (one hand found, see Test above).

On val, the extra fires are chimera_shadow_garden on idle 012 (46% of its
frames are called a sign) and repeats of chimera, whose take drops to idle for
over 0.5 s; the misses are chimera and divine_dogs.

Tried first: the mean over the whole sign, firing again only after idle (the
issue's wording): Levenshtein 0.78 at best on val. Idle frames called a sign
kept it from re-arming and diluted the mean of the next sign: 116 of 600 signs
missed at τ = 0.7.

Limits: splices jump straight into a held sign, so reaction is the window, not
forming the sign; 12 takes per split. Live webcam runs are the real check.

## Limits

One person, one sitting: cross-validation by take cannot measure other
lighting, distance, clothes or people. The real check is live webcam runs of
the realtime app. No sign of over- or underfitting, so no augmentation and no
temporal model for now.
