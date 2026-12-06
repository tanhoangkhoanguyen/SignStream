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
all 75 takes (~92 s per take, one process), compared with the C++ shards.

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
