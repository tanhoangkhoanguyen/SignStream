"""MediaPipe's pose detector (the pose landmarker's person detector) around its
ONNX model (docs/MODELS.md), in numpy: the reference for the C++ port (#67).

Spec (MediaPipe v0.10.14): pose_detector_graph.cc for the options,
pose_detector_graph_options.proto for the NMS threshold, pose_detection_cpu.pbtxt
for the input range. Decoding is the palm detector's (hands_onnx) with these
options.
"""

from pathlib import Path

import numpy as np
import onnxruntime as ort

from signstream.hands.get_models import MODELS_DIR
from signstream.hands.hands_onnx import (
    crop, decode_palms, letterbox, ssd_anchors, to_image, weighted_nms,
)

POSE_SIZE = 224
# SsdAnchorsCalculator options: 28x28 x 2, 14x14 x 2, then 7x7 x 6 = 2254 anchors.
POSE_STRIDES = (8, 16, 32, 32, 32)
POSE_NMS_IOU = 0.5   # min_suppression_threshold default
MIN_DETECTION = 0.5  # min_detection_confidence default
# Keypoints: 0 hip center, 1 full-body size and rotation, 2 shoulder center,
# 3 upper-body size and rotation (checked on pose.jpg, tests/hands/test_pose_onnx.py).
HIP, SHOULDER = 0, 2


class PoseDetector:
    """People in an RGB uint8 image, best score first: face boxes (n, 4) as
    xmin, ymin, xmax, ymax, keypoints (n, 4, 2) and scores (n,), frame pixels."""

    def __init__(self, session):
        self.session = session
        self.anchors = ssd_anchors(POSE_SIZE, POSE_STRIDES)  # once, not per image

    @classmethod
    def from_models(cls, models_dir: Path = MODELS_DIR) -> "PoseDetector":
        return cls(ort.InferenceSession(str(models_dir / "pose_detector.onnx"),
                                        providers=["CPUExecutionProvider"]))

    def __call__(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rect = letterbox(image.shape[1], image.shape[0])
        # Input in [-1, 1] (model metadata); the black border becomes -1, as
        # MediaPipe warps the uint8 image before scaling.
        x = crop(image, rect, POSE_SIZE) * 2 - 1
        raw_boxes, raw_scores = self.session.run(None, {"input_1": x[None]})
        boxes, keypoints, scores = weighted_nms(
            *decode_palms(raw_boxes[0], raw_scores[0], self.anchors, MIN_DETECTION, POSE_SIZE),
            POSE_NMS_IOU)
        return (to_image(boxes.reshape(-1, 2, 2), rect).reshape(-1, 4),
                to_image(keypoints, rect), scores)
