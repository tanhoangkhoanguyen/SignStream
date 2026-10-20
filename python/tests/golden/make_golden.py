"""Write golden inputs/outputs of normalize() and crop(); the C++ ports must match them.

    uv run python python/tests/golden/make_golden.py

Re-run only when normalize or crop changes; commit the .npy files.
"""

import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))  # python/, for `features`
from features import normalize  # noqa: E402
from hands_onnx import RotatedRect, crop, letterbox  # noqa: E402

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


if __name__ == "__main__":
    x = golden_input()
    np.save(HERE / "normalize_in.npy", x)
    np.save(HERE / "normalize_out.npy", normalize(x))
    image = np.random.default_rng(0).integers(0, 256, (48, 64, 3), np.uint8)  # RGB
    np.save(HERE / "crop_in.npy", image.astype(np.float32))
    np.save(HERE / "crop_out.npy", np.stack([crop(image, r, CROP_SIZE, b) for r, b in CROP_CASES]))
    print(f"wrote {len(x)} frames and {len(CROP_CASES)} crops to {HERE}")
