"""Tests for hands_onnx: MediaPipe's hand pipeline around the ONNX models."""

import numpy as np

from hands_onnx import RotatedRect, crop, letterbox, ssd_anchors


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


def image(w, h, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)


def test_crop_of_the_whole_image_is_the_image():
    img = image(16, 16)
    np.testing.assert_array_equal(crop(img, RotatedRect(8, 8, 16, 16), 16), img / np.float32(255))


def test_letterbox_pads_the_short_side_with_zeros_on_both_ends():
    img = np.full((4, 8, 3), 255, np.uint8)  # landscape 8x4
    rect = letterbox(8, 4)
    assert (rect.cx, rect.cy, rect.w, rect.h) == (4, 2, 8, 8)
    out = crop(img, rect, 8)
    assert (out[:2] == 0).all() and (out[6:] == 0).all() and (out[2:6] == 1).all()


def test_rotation_turns_a_hand_pointing_right_upright():
    # A bright marker right of center (the fingers of a hand pointing right).
    img = np.zeros((16, 16, 3), np.uint8)
    img[7:9, 12:15] = 255
    out = crop(img, RotatedRect(8, 8, 16, 16, np.pi / 2), 16)
    ys, xs = np.nonzero(out[..., 0] > 0.5)
    assert ys.max() < 5 and 6 <= xs.min() and xs.max() <= 9  # now above center


def test_crop_resamples_bilinearly():
    img = np.zeros((2, 2, 3), np.uint8)
    img[:, 1] = 255  # black | white
    row = crop(img, RotatedRect(1, 1, 2, 2), 8)[4, :, 0]
    assert ((row > 0) & (row < 1)).any()  # blended across the edge, not nearest
