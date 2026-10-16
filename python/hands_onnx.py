"""MediaPipe's hand pipeline around the ONNX models (docs/MODELS.md), in numpy.

Prototype for the C++ port: each step follows MediaPipe v1.1.0's graph and
calculators, so the C++ code can be checked against it step by step.
"""

from dataclasses import dataclass
from itertools import groupby

import cv2
import numpy as np

DETECTOR_SIZE = 192
# SsdAnchorsCalculator options from hand_detector_graph.cc. Each layer has
# aspect ratio 1.0 plus the interpolated scale (proto default 1.0): 2 anchors
# per cell. Anchor size is fixed at 1, so only centers matter.
STRIDES = (8, 16, 16, 16)
ANCHORS_PER_LAYER = 2


def ssd_anchors(size: int = DETECTOR_SIZE) -> np.ndarray:
    """Create 2016 fixed reference points (x, y) for decoding detector outputs.

    The model predicts positions relative to these anchors. The decoding step
    combines prediction i with anchor i to locate its box/keypoints.

    This function does not detect hands or crop/rotate images. Anchors depend
    only on the model configuration, so create them once and reuse every frame.
    """
    out = []

    # Group consecutive layers sharing a stride: one at 8, three at 16.
    # These settings must match the pretrained model.
    for stride, layers in groupby(STRIDES):
        # Cells per grid side, rounded up 192/8 = 24; 192/16 = 12.
        n = -(-size // stride)

        # Cell-center coordinates in [0, 1].
        # Adding 0.5 places each point at the center, rather than the edge.
        c = (np.arange(n) + 0.5) / n

        # Build a grid of reference points covering the image.
        y, x = np.meshgrid(c, c, indexing="ij")

        # Multiple predictions share each center:
        # stride 8: 1 layer × 2 = 2 anchors per cell;
        # stride 16: 3 layers × 2 = 6 anchors per cell.
        per_cell = len(list(layers)) * ANCHORS_PER_LAYER

        # Pair x/y coordinates, flatten in row order, and repeat each center
        # to match the number and ordering of the model's predictions.
        out.append(np.repeat(
            np.stack([x, y], -1).reshape(-1, 2),
            per_cell,
            axis=0,
        ))

    # Return (2016, 2) float32: 24×24×2 + 12×12×6 = 2016 anchors.
    return np.concatenate(out).astype(np.float32)


@dataclass
class RotatedRect:
    """Image region in pixels; rotation in radians, positive = clockwise on screen."""
    cx: float
    cy: float
    w: float
    h: float
    rotation: float = 0.0


def letterbox(width: int, height: int) -> RotatedRect:
    """The whole image padded to a centered square (keep_aspect_ratio in the detector)."""
    return RotatedRect(width / 2, height / 2, max(width, height), max(width, height))


def crop(image: np.ndarray, rect: RotatedRect, size: int) -> np.ndarray:
    """RGB uint8 image -> (size, size, 3) float32 in [0, 1]; outside the image is 0.

    As MediaPipe's OpenCV ImageToTensor: rect corners -> output corners,
    perspective warp, bilinear.
    """
    src = cv2.boxPoints((
        (rect.cx, rect.cy),
        (rect.w, rect.h),
        np.degrees(rect.rotation)
    ))
    dst = np.float32([
        [0, size], [0, 0], [size, 0], [size, size]
    ])
    out = cv2.warpPerspective(
        image,
        cv2.getPerspectiveTransform(src, dst),
        (size, size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT
    )
    return out.astype(np.float32) / 255
