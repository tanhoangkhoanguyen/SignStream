"""Write golden inputs/outputs of normalize(), crop(), decode_palms(),
weighted_nms() and palm_roi(); the C++
ports must match them.
Needs python/get_models.py and convert_models.py.

    uv run python python/tests/golden/make_golden.py

Re-run only when one of them changes; commit the .npy files.
"""

import sys
from dataclasses import astuple
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))  # python/, for `features`
from features import normalize  # noqa: E402
from get_models import MODELS_DIR, TEST_IMAGES  # noqa: E402
from hands_onnx import (DETECTOR_SIZE, RotatedRect, crop, decode_palms,  # noqa: E402
                        letterbox, palm_roi, ssd_anchors, to_image, weighted_nms)

CROP_SIZE = 32
# Detector letterbox; a rotated ROI partly outside the image (landmark model).
CROP_CASES = [(letterbox(64, 48), cv2.BORDER_CONSTANT),
              (RotatedRect(50, 20, 40, 30, 0.7), cv2.BORDER_REPLICATE)]


def hand(rng, x0, y0, w, h):
    """21 random points in [x0, x0+w] x [y0, y0+h] pixels, presence 1."""
    pts = np.zeros((21, 4), np.float32)
    pts[:, 0] = x0 + rng.random(21) * w
    pts[:, 1] = y0 + rng.random(21) * h
    pts[:, 2] = rng.normal(0, 0.1 * max(w, h), 21)
    pts[:, 3] = 1
    return pts


def golden_input() -> np.ndarray:
    """One frame per case in FORMAT.md, then random two-hand frames."""
    rng = np.random.default_rng(0)
    pairs = [
        (hand(rng, 150, 210, 110, 80), hand(rng, 330, 200, 90, 120)),  # two hands
        (hand(rng, 330, 200, 90, 120), hand(rng, 150, 210, 110, 80)),  # crossed: dx < 0
        (hand(rng, 150, 210, 110, 80), None),  # right hand only
        (None, hand(rng, 330, 200, 90, 120)),  # left hand only
        (None, None),  # no hands
        (hand(rng, 50, 50, 0.5, 0.4), hand(rng, 330, 200, 90, 120)),  # box < 1 px
        (hand(rng, -20, 400, 70, 100), hand(rng, 600, -10, 60, 60)),  # partly out of frame
    ]
    pairs += [(hand(rng, *rng.uniform(0, 500, 2), *rng.uniform(20, 200, 2)),
               hand(rng, *rng.uniform(0, 500, 2), *rng.uniform(20, 200, 2)))
              for _ in range(9)]
    out = np.zeros((len(pairs), 2, 21, 4), np.float32)
    for t, pair in enumerate(pairs):
        for s, h in enumerate(pair):
            if h is not None:
                out[t, s] = h
    return out


MIN_DETECTION = 0.5  # extract.DETECTION


def transforms(image: np.ndarray) -> list[np.ndarray]:
    """10 frames both languages make exactly: flips, quarter turns, halves."""
    h, w = image.shape[:2]
    turns = (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return [image, cv2.flip(image, 1), cv2.flip(image, 0), *(cv2.rotate(image, t) for t in turns),
            image[:, :w // 2], image[:, w // 2:], image[:h // 2], image[h // 2:]]


def palm_golden() -> dict[str, np.ndarray]:
    """Palms in frame pixels on the transforms of each test photo, decoded
    ("palms") and after weighted NMS ("nms"): (n, 19) rows of box, 7 keypoints
    (x, y), score ("_out"); and the count per frame ("_count")."""
    session = ort.InferenceSession(str(MODELS_DIR / "hand_detector.onnx"),
                                   providers=["CPUExecutionProvider"])
    anchors = ssd_anchors()
    out = {"palms": ([], []), "nms": ([], [])}
    for name in sorted(TEST_IMAGES):
        for frame in transforms(cv2.imread(str(MODELS_DIR / name))):
            rect = letterbox(frame.shape[1], frame.shape[0])
            x = crop(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), rect, DETECTOR_SIZE)[None]
            raw_boxes, raw_scores = session.run(None, {"input_1": x})
            decoded = decode_palms(raw_boxes[0], raw_scores[0], anchors, MIN_DETECTION)
            for key, (boxes, keypoints, scores) in (("palms", decoded),
                                                    ("nms", weighted_nms(*decoded))):
                rows, counts = out[key]
                rows.append(np.column_stack([to_image(boxes.reshape(-1, 2, 2), rect).reshape(-1, 4),
                                             to_image(keypoints, rect).reshape(-1, 14), scores]))
                counts.append(len(scores))
    return {name: array for key, (rows, counts) in out.items()
            for name, array in ((f"{key}_out", np.concatenate(rows).astype(np.float32)),
                                (f"{key}_count", np.float32(counts)))}


def roi_golden(nms: np.ndarray) -> np.ndarray:
    """Hand ROI of each palm row after NMS: (n, 5) cx, cy, w, h, rotation."""
    return np.float32([astuple(palm_roi(row[:4], row[4:18].reshape(-1, 2))) for row in nms])


if __name__ == "__main__":
    x = golden_input()
    np.save(HERE / "normalize_in.npy", x)
    np.save(HERE / "normalize_out.npy", normalize(x))
    image = np.random.default_rng(0).integers(0, 256, (48, 64, 3), np.uint8)  # RGB
    np.save(HERE / "crop_in.npy", image.astype(np.float32))
    np.save(HERE / "crop_out.npy", np.stack([crop(image, r, CROP_SIZE, b) for r, b in CROP_CASES]))
    palms = palm_golden()
    palms["rois_out"] = roi_golden(palms["nms_out"])
    for name, array in palms.items():
        np.save(HERE / f"{name}.npy", array)
    print(f"wrote {len(x)} frames, {len(CROP_CASES)} crops, {len(palms['palms_out'])} palms"
          f" and {len(palms['nms_out'])} after NMS in {len(palms['nms_count'])} frames to {HERE}")
