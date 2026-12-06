# C++ extractor on real takes (P4)

Machine: [HARDWARE.md](HARDWARE.md). Data: the 75 recorded takes (session s1,
600 frames each at 30 fps), C++ shards from `extract`.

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

Hands leaving and coming back: in idle s1_001 both hands leave (0 hands from
frame 387) and one is found again at frame 452; in idle s1_005, 0 hands from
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
- **Re-finding (#20):** in idle s1_001 and s1_005 the hand count matches
  MediaPipe through the frames where the hands leave and come back.

## Python flow vs C++ + ONNX (#31)

Same 75 takes (45,000 frames), output to fresh shards, AC power. Python: the
regular flow, `extract_all` (MediaPipe, one process). C++: `extract.exe`
(6 workers x 2 ORT threads, #28). Runs alternated C++ / Python, then a third C++ run.

| Flow | Runs (s) | Median | Per frame | Speedup |
|---|---|---|---|---|
| Python (MediaPipe) | 2912, 2684 | 2798 s | 62.2 ms | 1x |
| C++ + ONNX | 1025, 697, 569 | 697 s | 15.5 ms | **4.0x** |

C++ runs spread widely (laptop clocks under long load, [HARDWARE.md](HARDWARE.md));
even the slowest is 2.6x faster than the fastest Python run.

**Accuracy:** the `mlp_baseline` config trained on each flow's landmarks
(train split, early stopping on val), test once:

| Landmarks | Test raw (9,000 frames) | Idle precision (raw) | Test clean |
|---|---|---|---|
| Python | 88.03% | 0.626 | 100% (7,887 frames) |
| C++ | **96.30%** | **0.848** | 99.95% (8,647 frames) |

Raw frames are the fair comparison (same frames, as in realtime). MediaPipe loses
the hands in 3 whole takes (malevolent_shrine s1_003 in test, coffin s1_001 and
s1_005 in train): raw recall malevolent_shrine 0.0, divine_dogs 0.47,
mahito_lower 0.73. Its clean set is smaller and easier, so 100% there is not
better. The gap is the hands MediaPipe misses (presence above, #72).

## Where the time goes (#44)

One take per label (13 takes, 7,800 frames), one run each. Python: the steps of
`extract_take` timed one by one. C++: `extract.exe --profile`, stage times
summed over the 6 workers, so ms/frame is per worker.

| Stage | Python ms/frame | Share | C++ ms/frame (per worker) | Share |
|---|---|---|---|---|
| Decode (C++: waiting for the prefetch thread) | 0.89 | 1.3% | 0.15 | 0.2% |
| BGR -> RGB, mp.Image | 0.45 | 0.7% | | |
| Hand models (C++: palm + landmark) | 64.93 | 97.8% | 6.56 + 58.91 | 99.8% |
| Results -> frame | 0.11 | 0.2% | | |
| Write shards | 0.00 | 0.0% | 0.00 | 0.0% |
| **Wall** | 521.8 s (66.9 ms/frame) | | 102.9 s (13.2 ms/frame) | |

The hand models are the bottleneck in both. Per frame they cost about the same
(64.9 vs 65.5 ms per worker, the C++ workers sharing the cores): the speedup
comes from running 6 takes at once (#28) with decode off the inference thread
(#27), which the one-process Python flow does not do.
