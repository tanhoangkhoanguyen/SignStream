"""Tests for hands_onnx: MediaPipe's hand pipeline around the ONNX models."""

import numpy as np

from hands_onnx import ssd_anchors


def test_anchor_count_matches_the_model():
    assert ssd_anchors().shape == (2016, 2)  # palm detector outputs 2016 boxes


def test_anchor_layout():
    a = ssd_anchors()
    # Stride 8: 24x24 cells, 2 anchors each; cells row by row, x fastest.
    np.testing.assert_allclose(a[:4], [[0.5 / 24, 0.5 / 24]] * 2 + [[1.5 / 24, 0.5 / 24]] * 2)
    np.testing.assert_allclose(a[2 * 24], [0.5 / 24, 1.5 / 24])  # second row
    np.testing.assert_allclose(a[1151], [23.5 / 24, 23.5 / 24])
    # Three stride-16 layers merged: 12x12 cells, 6 anchors each.
    np.testing.assert_allclose(a[1152:1159], [[0.5 / 12, 0.5 / 12]] * 6 + [[1.5 / 12, 0.5 / 12]])
    np.testing.assert_allclose(a[-1], [11.5 / 12, 11.5 / 12])
