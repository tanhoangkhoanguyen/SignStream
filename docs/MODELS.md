# Hand models (ONNX)

The C++ extractor runs MediaPipe's two hand models with ONNX Runtime. They are
converted from the same `models/hand_landmarker.task` (float16 v1, sha256-pinned
in `python/signstream/hands/get_models.py`) that the Python extractor uses, so both run the same
weights. Neither file is versioned.

| File | Source in the `.task` |
|------|-----------------------|
| `models/hand_detector.onnx` | `hand_detector.tflite` (palm detector) |
| `models/hand_landmarks_detector.onnx` | `hand_landmarks_detector.tflite` |

Convert with `python/signstream/hands/convert_models.py` (command in the README): tf2onnx 1.17.0,
TensorFlow 2.21.0, opset 17.

## Inputs

Both models take `input_1`, float32, NHWC, **RGB in [0, 1]** (pixel / 255; from
the models' metadata, `NormalizationOptions` mean 0, std 255), with a dynamic
batch `n` (see Batch).

| Model | `input_1` shape |
|-------|-----------------|
| Palm detector | `[n, 192, 192, 3]` |
| Landmark model | `[n, 224, 224, 3]` |

## Palm detector outputs

| Name | Shape | Meaning |
|------|-------|---------|
| `Identity` | `[n, 2016, 18]` | Per anchor: box (4 values) + 7 palm keypoints (x, y), raw regressions |
| `Identity_1` | `[n, 2016, 1]` | Per anchor: score logit (ranges -19.5 to 2.9 on the check inputs) |

Anchor generation and decoding (box layout, scale, sigmoid) are not in the
model; `python/signstream/hands/hands_onnx.py` ports them with the rest of the pipeline.

## Landmark model outputs

| Name | Shape | Meaning |
|------|-------|---------|
| `Identity` | `[n, 63]` | 21 landmarks (x, y, z), pixels of the 224x224 crop |
| `Identity_1` | `[n, 1]` | Hand presence probability |
| `Identity_2` | `[n, 1]` | Probability the hand is a **right** hand (> 0.5 → `Right`) |
| `Identity_3` | `[n, 63]` | World landmarks, metres (unused) |

Checked on MediaPipe's test photos of right hands (`right_hands.jpg`) and their
mirror image (`left_hands.jpg`), each upright hand cropped and resized to 224:

- `Identity_1` was 0.995 on a hand, 0.03 on an upside-down crop (the model
  needs the rotated crop, #18).
- `Identity_2` was 0.927 where MediaPipe said `Right` (score 0.943) and 0.078
  where it said `Left` (score 0.956). So it is P(right) on raw, unmirrored
  frames, as FORMAT.md assumes.
- `Identity` scaled back to the image was within 4 px of MediaPipe's landmarks,
  with an axis-aligned crop instead of MediaPipe's rotated one.

The metadata lists the landmark outputs in another order (handedness, presence,
landmarks, world); the table above follows the model's actual output order.

## Conversion check

`convert_models.py` runs each ONNX model and its TFLite original on 20 noise
images plus the two test photos (whole and halved), and fails if any output
differs by more than:

| Output | Max abs difference | Why |
|--------|--------------------|-----|
| Pixel outputs (boxes, keypoints, landmarks) | 1e-2 px | 1% of the strictest landmark budget (1 px, #19) |
| Detector score logits | 1e-3 | Probability error ≤ 2.5e-4 near the 0.5 threshold |
| Presence, handedness, world landmarks | 1e-4 | Compared to 0.5 thresholds; world landmarks in metres |

Measured: at most 2.3e-4 px on pixel outputs and 3.9e-5 on logits. There is no
standard tolerance for converted models, so these are set from our own error
budgets; behaviour end to end is checked against MediaPipe in #53 and #24.

## Pipeline check

`python/signstream/hands/hands_onnx.py` ports MediaPipe's hand pipeline (v1.1.0 graphs, listed
in its docstring) around the two ONNX models, in IMAGE and VIDEO mode.
`python/tests/test_hands_parity.py` runs it and MediaPipe on the two test
photos letterboxed to 640x480: same hands, mean landmark error < 0.5 px per
hand (measured 0.1 px). In VIDEO mode, on a take of each photo moving, gone
for 2 black frames, then back: same hands on every frame (measured 0.08 px),
and the palm detector runs on 3 of 12 frames, as MediaPipe skips it while
`num_hands` hands are tracked.

One MediaPipe quirk is kept: the palm ROI's target angle is set to `90` in a
field read as radians, so hands are turned to ~116.6° instead of 90°. Using
90° (π/2) gives 3.3 px mean error against MediaPipe.

## Batch

The realtime app runs one crop per person (#67) in one call, so
`convert_models.py` makes both hand models' batch axis dynamic: each Reshape to
batch 1 becomes 0 (copy the input's batch). It checks the check inputs one by
one and all in one batch against TFLite; batch 3 equals 3 single runs exactly.
Measured A/B, alternating runs: batch 1 as fast as the static model, batch 3 in
0.68x the time of 3 single runs (both models). `OnnxModel` binds batch 1.

## Pose detector (multi-person, #67)

`models/pose_detector.onnx` comes from `pose_detector.tflite` in
`models/pose_landmarker_lite.task` (float16 v1, sha256-pinned in `get_models.py`);
only this person detector is used, not the pose landmark model. Its weights
are stored sparse, which tf2onnx cannot convert, so `convert_models.py`
densifies them first (same values) and checks the ONNX model against the
original sparse TFLite (measured: 1.1e-3 px, 5.6e-4 on logits).

- Input `input_1` `[1, 224, 224, 3]`, RGB in **[-1, 1]** (metadata mean 127.5,
  std 127.5; MediaPipe letterboxes with black, which becomes -1).
- Outputs: `Identity` `[1, 2254, 12]` per anchor: face box (4 values) + 4
  keypoints (x, y), raw regressions in input pixels; `Identity_1`
  `[1, 2254, 1]` score logit.
- Keypoints: 0 hip center, 1 full-body size and rotation, 2 shoulder center,
  3 upper-body size and rotation (checked on `pose.jpg`).
- Decoding as the palm detector, with 224 input, strides 8, 16, 32, 32, 32
  (2254 anchors) and weighted NMS at IoU 0.5 (`pose_detector_graph.cc`,
  `pose_detector_graph_options.proto`). Reference: `python/signstream/hands/pose_onnx.py`.
- p50 6.0 ms on this machine (ORT default threads), vs 7.9 ms for the palm detector.
