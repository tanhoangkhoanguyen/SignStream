# Per-frame classifier (#46, #47)

Machine: [HARDWARE.md](HARDWARE.md), CPU only. Data: one person, one session
(s1), 75 takes; split by take (docs/TRAINING.md, Split).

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

## Limits

One person, one session: cross-validation by take cannot measure other
lighting, distance, clothes or people. The real check is the continuous
recording and the realtime demo (#51). No sign of over- or underfitting, so no
augmentation (#45) and no temporal model (#48) for now.
