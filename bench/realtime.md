# Realtime latency (#36)

Machine: [HARDWARE.md](HARDWARE.md). Stages from `realtime.exe --log`'s latency log
(`python -m signstream.bench.latency`): `features` = decoded frame to hand
features, `classified` = features to classifier, activation and combos done
(#34), `displayed` = to the window drawn, `end_to_end` = all. Runs before #34
have no `classified` stage: their `displayed` is the window alone.

## Real takes replayed (#38)

First step of `run_all` (README, Benchmarks): the first test take of each label
(13 takes, 7,800 frames, one person seated) played through `realtime.exe --log`
at 30 fps as camera input, 3 rounds; AC power, other apps closed, the laptop
left alone. Median over the rounds of each round's p50 / p99 (ms):

| Stage | p50 | p99 |
|---|---|---|
| features | 18.4 | 28.9 |
| classified | 0.1 | 0.1 |
| displayed | 1.2 | 1.9 |
| **end_to_end** | **19.7** | **30.5** |

42 of 7,800 frames dropped (0.5%); end-to-end p50 per round 19.6 / 19.8 /
19.7 ms. The same replay on a busy, warm laptop (after hours of load, with antivirus
scans and IDE indexing) gave p50 ~50 ms and 13% of frames dropped: measure on
an idle machine.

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

## Up to 3 players (#67)

Laptop on AC power, other apps closed (CPU 16-30% busy before the runs),
Windows power scheme Balanced. A measurement build of `realtime.exe` (not
committed) timed `PlayerFeatures::run` per frame. Videos: 10 s, 30 fps,
1280x669, MediaPipe's `male_full_height_hands.jpg` in thirds of the frame:

- **1**: one man, both hands tracked.
- **3**: three men, 6 hands tracked.
- **3, one hand each**: the held-out hand blacked out, so each player tracks
  one hand and the palm detector runs on every frame (the worst case).

3 interleaved runs per config, frames with hands, p50 / p99 ms pooled.

| People | Per frame | Capture to displayed | Dropped of 300 |
|---|---|---|---|
| 1 | 20.4 / 30.0 | 22.1 / 33.5 | 3 |
| 3 | 23.3 / 50.5 | 27.3 / 54.6 | 8 |
| 3, one hand each | 39.1 / 50.0 | 57.3 / 83.5 | 60 |

The pose detector runs on its own thread (2 ORT threads) alongside the hands,
which use the ROIs of the last frame. Per frame, one after the other instead:
1: 21.8 / 34.2, 3: 37.4 / 201.7, 3 one hand each: 43.2 / 52.0. The two models
alone (pose, landmark batch 6, Python, 150 alternating runs): one after the
other 24.7 / 27.1, alongside 21.4 / 24.9.

The costs (per frame): landmark model ~24 ms for 6 hands (~3.8 ms per hand);
palm detector ~24 ms for 3 crops when players miss a hand.

Tried and rejected, per frame p50 / p99 ms for 1 / 3 / 3 one hand each:

| Option | 1 | 3 | 3, one hand each | Why not |
|---|---|---|---|---|
| Default (kept) | 20.4 / 30.0 | 23.3 / 50.5 | 39.1 / 50.0 | |
| P-cores only (affinity 0xF) | 15.3 / 24.4 | 39.2 / 58.6 | 50.9 / 57.4 | 4 threads too few for 6 hands |
| E-cores only | 27.9 / 257.6 | 36.6 / 45.9 | 51.8 / 82.9 | slower |
| Hand models on 4 threads | 20.7 / 34.9 | 33.8 / 40.1 | 42.6 / 69.8 | slower with 3 |
| Hand models on 2 threads | 15.4 / 35.3 | 37.2 / 47.8 | 46.3 / 60.4 | slower with 3 |
| Pose detector every 3rd frame | 18.0 / 30.1 | 24.2 / 46.3 | 35.9 / 46.3 | small gain: the landmark model is the critical path |
| INT8 landmark model | 17.2 / 24.8 | 23.1 / 44.7 | 34.3 / 47.9 | inaccurate (below) |

INT8: static QDQ quantization, per-channel weights, calibrated on 401 hand
crops of two signing videos, compared on 414 crops of a third video and the
test photos. Six variants (MinMax, Percentile, Entropy, first and last layers
float, Conv only, depthwise float): best mean landmark error ~5 px on the
224 crop (budget 1 px, #19), presence decisions flipped on ~7% of crops,
handedness on ~5% of hands.

Processing every 2nd or 3rd frame (15 or 10 fps) fits any case in time, but
tracking loses hands: on three signing videos (30 s each, Python reference of
the per-player logic), against every frame on the same frames, hands found
1.49 -> 1.33 (15 fps) -> 1.27 (10 fps) on the most two-handed video, the hand
count differing on 14-26% of frames; the palm detector runs more often
(40% -> 53% of frames). The classifier would also have to train at that rate.

**Choice: every frame at 30 fps, default threads, pose detector alongside the
hands.** Capture to displayed stays under 100 ms at p99 in all three cases.
With 3 players each missing a hand, ~20% of frames are dropped (accepted).
