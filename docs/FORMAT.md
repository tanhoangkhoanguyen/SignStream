# Landmark format

The contract between the Python and C++ extractors, training, and the realtime
app. Both implementations must follow it exactly; parity tests check this.

## Input frames

Feed MediaPipe the **raw camera frame, never mirrored**. Mirroring is for
display only. If one path mirrors and the other does not, the left/right slots
swap and every two-hand sign breaks.

A mirrored source (e.g. a selfie video) must be un-mirrored first.

## Detector

MediaPipe hand landmarker (`models/hand_landmarker.task`, from
`python/signstream/hands/get_models.py`) in VIDEO mode: `num_hands = 2`, detection, presence and
tracking confidence all 0.5. Frame `i` has timestamp `round(i × 1000 / fps)` ms.
One change: while a hand is missing, new palms take priority over the tracked hand,
so a hand touching the tracked one is not dropped (`HandPipeline.track`).

## Per-frame tensor

`float32`, shape `(2, 21, 4)`: 2 hand slots × 21 landmarks × `(x, y, z, presence)`.

A take is `(T, 2, 21, 4)`: its T frames in recording order.

| Channel    | Value (raw, as stored)                                  |
|------------|---------------------------------------------------------|
| `x`        | MediaPipe `x × image width` (pixels)                    |
| `y`        | MediaPipe `y × image height` (pixels)                   |
| `z`        | MediaPipe `z × image width` (MediaPipe scales z like x) |
| `presence` | 1 if the hand was detected, else 0                      |

Pixels, not MediaPipe's 0–1 units: those scale x by width and y by height, so a
640x480 frame would stretch distances.

A missing hand is all zeros, including `presence`. A frame with no hands is
all zeros.

Landmark order is MediaPipe's: 0 = wrist, 9 = middle finger MCP, etc.

## Hand slots

Slot 0 = the hand on the left of the image, usually the person's right hand
(raw frames); slot 1 = the other hand.

- **Two hands:** the hand whose wrist has the smaller `x` gets slot 0 (on raw
  frames the person's right hand appears on the left of the image). Equal `x`:
  keep MediaPipe's detection order.
- **One hand:** MediaPipe handedness: `Right` → slot 0, `Left` → slot 1
  (checked on raw frames).

Crossed hands can flip the wrist order between frames; see "Hand slot swap
rate" in [TRAINING.md](TRAINING.md).

## Normalization

Applied when loading, not when storing, so it can change without
re-extracting. Two parts per frame:

**1. Hand shape** (per hand, as in SPOTER). For each present hand, using pixel
`x, y`:

1. Bounding box of the 21 points: width `w`, height `h`.
2. Grow the short side to make it square, then add a 10% margin:
   side `S = 1.2 × max(w, h)`, box centered on the original box.
3. `x, y ← (x, y − box corner) / S`, so the hand lies in [0, 1].
   `z ← z / S`. `presence` stays 1.
4. If `S < 1` pixel, treat the hand as missing.

A square box keeps the hand's proportions (no stretching).

**2. Hand relation** (ours; SPOTER gets this from body pose, which we don't
use). Two numbers per frame:

`(dx, dy) = (wrist₁ − wrist₀) / mean(S₀, S₁)` using pixel wrist positions,
or `(0, 0)` if either hand is missing.

Example: wrists 100 px apart horizontally, both boxes 80 px: `dx = 1.25`.
Standing elsewhere in the frame or closer to the camera gives about the same
numbers, and "far apart", "touching", "slightly apart" stay distinguishable.

**Model input per frame:** the `(2, 21, 4)` normalized hands, flattened, plus
`(dx, dy)` = 170 floats. Missing hands stay all zeros.

## Storage

Under `data/landmarks/`:

- `shard_000.npy`, `shard_001.npy`, …: `float32`, shape `(N, 2, 21, 4)`. Takes
  are concatenated along the frame axis. A shard holds whole takes only and is
  at most 64 MB (~99k frames).
- `index.csv`: `take_id, shard, offset, length`. `shard` is the file name
  (`shard_000.npy`); `offset` and `length` are in frames: frame `i` of a take =
  `shard[offset + i]`.

Every take in `data/manifest.csv` has exactly one row in `index.csv`. All
frames are stored; cleaning drops frames at load time by `(take_id, i)`.
