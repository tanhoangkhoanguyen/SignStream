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
