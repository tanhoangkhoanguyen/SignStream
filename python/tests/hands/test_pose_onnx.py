"""Tests for pose_onnx: MediaPipe's pose detector around its ONNX model."""

import cv2
import numpy as np
import pytest

from signstream.hands.get_models import MODELS_DIR, POSE_IMAGES
from signstream.hands.hands_onnx import ssd_anchors
from signstream.hands.pose_onnx import HIP, POSE_SIZE, POSE_STRIDES, SHOULDER, PoseDetector

PHOTO = MODELS_DIR / next(iter(POSE_IMAGES))
needs_model = pytest.mark.skipif(
    not (PHOTO.is_file() and (MODELS_DIR / "pose_detector.onnx").is_file()),
    reason="run signstream.hands.get_models and convert_models (README)",
)


def test_anchor_layout():
    a = ssd_anchors(POSE_SIZE, POSE_STRIDES)
    assert a.shape == (2254, 2)  # the model outputs 2254 boxes
    # Stride 16 after 28x28 x 2: 14x14 cells, 2 anchors each.
    np.testing.assert_allclose(a[1568:1571], [[0.5 / 14, 0.5 / 14]] * 2 + [[1.5 / 14, 0.5 / 14]])
    # Three stride-32 layers merged: 7x7 cells, 6 anchors each.
    np.testing.assert_allclose(a[1960:1967], [[0.5 / 7, 0.5 / 7]] * 6 + [[1.5 / 7, 0.5 / 7]])
    np.testing.assert_allclose(a[-1], [6.5 / 7, 6.5 / 7])


@pytest.fixture(scope="module")
def detector():
    return PoseDetector.from_models()


@pytest.fixture(scope="module")
def photo():
    return cv2.cvtColor(cv2.imread(str(PHOTO)), cv2.COLOR_BGR2RGB)  # 1000x667, one man


@needs_model
def test_finds_the_person_and_his_body_points(detector, photo):
    boxes, keypoints, scores = detector(photo)
    assert len(scores) == 1 and scores[0] > 0.9
    # Read off the photo: head ~(480, 270), shoulders ~(490, 318), hips ~(493, 470).
    x0, y0, x1, y1 = boxes[0]
    assert x0 < 480 < x1 and y0 < 270 < y1
    np.testing.assert_allclose(keypoints[0, SHOULDER], [490, 318], atol=30)
    np.testing.assert_allclose(keypoints[0, HIP], [493, 470], atol=30)


@needs_model
def test_keeps_people_side_by_side_apart(detector, photo):
    person = cv2.resize(photo[230:667, 380:620], (213, 480))
    frame = np.hstack([person] * 3 + [np.zeros((480, 1, 3), np.uint8)])
    _, keypoints, scores = detector(frame)
    assert len(scores) == 3
    assert sorted(int(x // 213) for x in keypoints[:, HIP, 0]) == [0, 1, 2]


@needs_model
def test_finds_nobody_in_a_black_frame(detector):
    assert len(detector(np.zeros((480, 640, 3), np.uint8))[2]) == 0
