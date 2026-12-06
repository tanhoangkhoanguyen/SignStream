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
