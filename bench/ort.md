# ONNX Runtime threading (#29)

Machine: [HARDWARE.md](HARDWARE.md). CPU execution provider only (no NVIDIA GPU).
Graph optimizations: ORT's default level, `ORT_ENABLE_ALL`.

## Problem

Each ONNX Runtime session has its own intra-op thread pool, one thread per
physical core (10 here). By default those threads busy-wait ("spin") after a
run. The pipeline has two sessions (palm, landmark) plus FFmpeg decode threads,
so the spinning threads of one take the cores the others need.

## Results (preliminary)

`extract --profile` on 10 synthetic takes (90 frames each, FFV1 640x480, the
test photos moving), ms per frame for decode + palm + landmark, two runs each.
Not yet the conditions in HARDWARE.md (median of 3, power mode fixed): re-run on
real takes.

| Config | Two hands (palm rarely runs) | One hand (palm every frame) |
|---|---|---|
| Spinning, default threads (ORT default) | 28.7, 24.4 | 58.7, 71.4 |
| **No spinning, default threads** | **18.2, 17.2** | **19.9, 24.4** |
| No spinning, 1 thread | 23.0, 18.9 | |
| No spinning, 2 threads | 16.3, 15.0 | 27.6, 31.8 |
| No spinning, 4 threads | 14.4, 16.3 | 29.2, 22.1 |
| No spinning, 6 threads | 17.7, 17.5 | |
| Spinning, 4 threads | 14.8, 14.3 | 22.8, 22.5 |

With spinning on, decode alone went from ~0.5 to ~7.8 ms per frame on the
one-hand takes: the spinning ORT threads starve FFmpeg.

## Choice

**No spinning, ORT's default thread count**, fixed in `src/vision/onnx_model.cpp`:
1.5x faster on two-hand takes and ~3x on one-hand takes than ORT's default, and
within noise of the best tried config in both. A fixed thread count wins only on
two-hand takes and ties the result to this CPU, so it stays at the default.

Re-checked with decoding on its own thread (#27): palm and landmark times did
not get slower ([results.csv](results.csv)).

`extract` now runs several takes at once instead (#28): one worker per 2
hardware threads, 2 ORT threads per model each, ~2x faster than one take on the
default threads ([results.csv](results.csv)). The default above still holds for
one take at a time (`track`).
