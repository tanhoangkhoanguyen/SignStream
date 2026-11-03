# Realtime latency (#36)

Machine: [HARDWARE.md](HARDWARE.md). Stages from `realtime.exe`'s latency log
(`python -m signstream.bench.latency`): `features` = decoded frame to hand
features, `displayed` = features to the window drawn, `end_to_end` = both.

## Window refresh: `waitKey(1)` vs `pollKey()`

`cv::waitKey(1)` asks for 1 ms but sleeps until a Windows timer tick, so
drawing the window took ~10 ms, a third of the frame's latency.
`cv::pollKey()` draws the window and returns without waiting.

Preliminary: a synthetic 300-frame HuffYUV take (a test photo moving) played at
30 fps as camera input, 4 interleaved runs each, median of the runs' p50 (ms).
Not yet the real 5-min webcam run.

| Refresh | displayed p50 | end_to_end p50 |
|---|---|---|
| `waitKey(1)` | 10.2 | 31.1 |
| **`pollKey()`** | **1.7** | **20.3** |

Both builds had runs with stalls of 0.3 to 1 s (p99), from other load on the
laptop; the p50 values stayed steady.

**Choice: `pollKey()`**, ~10 ms less per frame.

## Pose detector alongside the hands (#67)

With 3 players, a frame runs the pose detector (batch 1) and the landmark model
(batch 6, all hands tracked). Neither needs the other's result: the hands use
the ROIs of the last frame. Preliminary: the laptop was loaded (CPU ~60-75%
busy from other apps), so absolute numbers are high; runs interleaved.

The two models alone (Python, ORT 1.31, no spinning, p50 / p99 ms over 150
alternating runs, two rounds):

| Config | Round 1 | Round 2 |
|---|---|---|
| One after the other, default threads | 40.6 / 139.4 | 42.0 / 59.7 |
| One after the other, 8 threads each | 43.7 / 146.1 | 45.1 / 58.6 |
| **Pose (2 threads) alongside landmark (default)** | **32.3 / 116.6** | **35.6 / 46.5** |
| Pose (4 threads) alongside landmark (8) | 32.5 / 113.5 | 33.8 / 56.8 |
| Pose (1 thread) alongside landmark (8) | 39.0 / 150.9 | 43.9 / 74.2 |

`realtime.exe` on a 3 s video (1280x669, 30 fps) of MediaPipe's
`male_full_height_hands.jpg` 3 times side by side, `features` p50 / p99 ms and
frames dropped of 90, 3 interleaved runs each:

| People | One after the other | Pose alongside |
|---|---|---|
| 3 | 67.1 / 91.4, 63.3 / 92.4, 61.5 / 81.9 (25-30 dropped) | 59.5 / 95.6, 54.0 / 80.3, 54.5 / 77.1 (16-21 dropped) |
| 1 | 20.8 / 32.3 (3 dropped) | 19.2 / 27.0 (2 dropped) |

**Choice: pose detector on its own thread (2 ORT threads), alongside the
hands** (`PlayerFeatures`): ~12% less per frame in the app, ~20% for the
models alone. A new player's hands then start one frame later. 3 players
still exceed 33 ms on the loaded laptop: re-measure under the conditions in
HARDWARE.md.
