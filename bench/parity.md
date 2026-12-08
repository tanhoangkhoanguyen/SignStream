# C++ extractor on real takes (P4)

Machine: [HARDWARE.md](HARDWARE.md). Data: the first 75 recorded takes
(600 frames each at 30 fps), C++ shards from `extract`.

## Tracking (#20)

`track.exe <take>` on every take. The palm detector runs on the first frame and
on every frame with fewer than 2 tracked hands.

| Takes | Palm detector, share of frames |
|---|---|
| 35 steady two-hand takes (malevolent_shrine, coffin, nue, mahoraga, ishigori, yuta, mahito_upper) | 0.2% each: the first frame only |
| uro, mahito_lower (10) | 0.2–2.5% |
| chimera_shadow_garden (5) | 0.3–24.3% |
| divine_dogs (5) | 6.3–65.3%: overlapping hands, one is often lost |
| unlimited_void (5, one hand) | 100%: it looks for a second hand every frame |
| idle (15) | 0.2–84% |

Hands leaving and coming back: in idle 001 both hands leave (0 hands from
frame 387) and one is found again at frame 452; in idle 005, 0 hands from
frame 265, one found again at 303.

## Parity with the Python extractor (#24, #21, #54)

`uv run python -m signstream.etl.parity`: the Python reference (MediaPipe) on
all 75 takes (one process; speed below), compared with the C++ shards.

**Frame count (#54):** equal on all 75 takes (C++ decoder vs OpenCV in Python).

| Label | Presence agreement | Mean px | p95 px | Swapped / two-hand frames |
|---|---|---|---|---|
| chimera_shadow_garden | 88.83% | 1.22 | 5.94 | 0 / 2236 |
| coffin_of_the_iron_mountain | 79.97% | 0.40 | 1.28 | 0 / 1798 |
| divine_dogs | 86.25% | 5.83 | 25.31 | 13 / 1568 |
| idle | 99.77% | 0.20 | 1.50 | 0 / 7064 |
| ishigori | 100.00% | 0.06 | 0.16 | 0 / 3000 |
| mahito_lower | 87.43% | 0.84 | 2.84 | 0 / 2234 |
| mahito_upper | 97.43% | 0.22 | 0.82 | 0 / 2846 |
| mahoraga | 100.00% | 0.98 | 1.66 | 14 / 3000 |
| malevolent_shrine | 90.00% | 0.29 | 1.04 | 0 / 2400 |
| nue | 100.00% | 0.28 | 1.14 | 1 / 3000 |
| unlimited_void | 100.00% | 2.80 | 4.43 | 0 / 0 |
| uro | 100.00% | 0.07 | 0.15 | 0 / 2986 |
| yuta | 100.00% | 0.11 | 0.35 | 0 / 3000 |
| **All** | **95.28%** | **0.77** | **3.05** | **28 / 35132** |

Acceptance (mean < 2 px, presence > 95%) is met overall. Per label:

- **Presence:** almost every disagreement is a hand C++ finds and MediaPipe
  misses (hand slots over all frames, C++ only vs Python only): coffin 1202 vs
  0, mahito_lower 753 vs 1, malevolent_shrine 600 vs 0, chimera 560 vs 110.
  This is the palms-first change (#72): a second hand touching the tracked one
  is kept. Only divine_dogs goes both ways (459 vs 366).
- **Error:** unlimited_void 2.8 px: with one hand, C++ crops from the palm
  detector every frame (palms first), MediaPipe from the last landmarks.
  divine_dogs 5.8 px: the hands overlap and the two pick different hands.
- **Slots (#21):** 17 of the 28 swapped frames are ties: wrists within 10 px in
  x (median 71 px), and the landmarks agree within 8 px once swapped, so a
  sub-pixel difference flips the order. The other 11 (divine_dogs) are
  different detections, not a slot rule difference.
- **Re-finding (#20):** in idle 001 and 005 the hand count matches
  MediaPipe through the frames where the hands leave and come back.

### All 150 takes (#38)

From `run_all` (README, Benchmarks), same comparison. Labels with 5 takes are
the same takes as above.

| Label | Takes | Presence agreement | Mean px | p95 px | Swapped / two-hand frames |
|---|---|---|---|---|---|
| chimera_shadow_garden | 5 | 88.83% | 1.22 | 5.94 | 0 / 2236 |
| coffin_of_the_iron_mountain | 5 | 79.97% | 0.40 | 1.28 | 0 / 1798 |
| divine_dogs | 15 | 73.20% | 9.71 | 51.70 | 44 / 3095 |
| idle | 35 | 98.39% | 1.05 | 3.16 | 1 / 12909 |
| ishigori | 15 | 99.18% | 0.07 | 0.19 | 0 / 8853 |
| mahito_lower | 10 | 85.02% | 1.61 | 6.77 | 1 / 3619 |
| mahito_upper | 10 | 89.58% | 0.61 | 3.37 | 0 / 4228 |
| mahoraga | 15 | 99.59% | 0.71 | 1.77 | 14 / 8918 |
| malevolent_shrine | 10 | 94.99% | 0.35 | 1.35 | 0 / 5399 |
| nue | 5 | 100.00% | 0.28 | 1.14 | 1 / 3000 |
| unlimited_void | 5 | 100.00% | 2.80 | 4.43 | 0 / 0 |
| uro | 5 | 100.00% | 0.07 | 0.15 | 0 / 2986 |
| yuta | 15 | 99.99% | 0.11 | 0.28 | 1 / 8998 |
| **All** | **150** | **93.75%** | **1.32** | **4.60** | **62 / 66039** |

Presence is now below 95% overall. C++ finds 7,773 hand slots MediaPipe misses
(coffin 1,202, mahito_lower 1,613, mahito_upper 1,235: palms first, #72);
MediaPipe finds 3,470 C++ misses, 3,063 of them in divine_dogs. There the
overlapping hands go both ways and the two often track different hands, hence
its 9.7 px.

## Python flow vs C++ + ONNX (#31)

`run_all` (README, Benchmarks) on all 150 takes (90,000 frames), output to
fresh shards; AC power, other apps closed, the laptop left alone overnight
(results.csv rows of 2026-12-08). Python: the regular flow, `extract_all`
(MediaPipe, one process). C++: `extract.exe` (6 workers x 2 ORT threads, #28).
Runs alternated C++ / Python, then two more C++ runs.

| Flow | Runs (s) | Median | Per frame | Speedup |
|---|---|---|---|---|
| Python (MediaPipe) | 1637 | 1637 s | 18.2 ms | 1x |
| C++ + ONNX | 747, 765, 755 | 755 s | 8.4 ms | **2.2x** |

Earlier runs made while the laptop was in use measured 4.0x (first 75 takes,
2026-12-06: Python 62.2 ms/frame) and 4.4x (150 takes, 2026-12-07: Python
53.2 ms/frame, C++ median 1091 s). Busy and warm, the laptop slowed the
one-process Python flow 3x per frame and the C++ extractor only 1.45x, which
inflated the speedup. Measure on an idle machine.

**Accuracy:** the `mlp_v2` config of [models.md](models.md) trained on each
flow's landmarks (train split, early stopping on val), test once:

| Landmarks | Test raw (18,000 frames) | Idle precision (raw) | Test clean |
|---|---|---|---|
| Python | 88.25% | 0.751 | 98.60% (14,827 frames) |
| C++ | **89.77%** | **0.775** | **98.72%** (15,386 frames) |

The C++ row is `mlp_v2` itself (same landmarks, same seed). Raw frames are the
fair comparison (same frames, as in realtime). The gap is mahito_lower, raw
recall 0.74 vs 0.92, where MediaPipe misses hands (presence above);
divine_dogs is low in both (0.45 vs 0.47, overlapping hands). With the first
75 takes and the first model config the gap was wider (88.03% vs 96.30%).

## Where the time goes (#44)

The first take of each label (13 takes, 7,800 frames), one run each, in the
same `run_all`. Python: the steps of `extract_take` timed one by one. C++:
`extract.exe --profile`, stage times summed over the 6 workers, so ms/frame is
per worker.

| Stage | Python ms/frame | Share | C++ ms/frame (per worker) | Share |
|---|---|---|---|---|
| Decode (C++: waiting for the prefetch thread) | 0.57 | 3.3% | 0.09 | 0.2% |
| BGR -> RGB, mp.Image | 0.21 | 1.2% | | |
| Hand models (C++: palm + landmark) | 16.64 | 95.2% | 4.93 + 42.49 | 99.8% |
| Results -> frame | 0.06 | 0.3% | | |
| Write shards | 0.00 | 0.0% | 0.00 | 0.0% |
| **Wall** | 139.5 s (17.9 ms/frame) | | 66.8 s (8.6 ms/frame) | |

The hand models are the bottleneck in both. Per frame a C++ worker spends
47.4 ms in them, 2.8x Python's 16.6 ms: its 6 workers (12 ORT threads) share
the 10 cores, 8 of them efficiency cores, while the Python process runs alone.
The speedup comes only from running 6 takes at once (#28), with decode off the
inference thread (#27).
