"""Tests for extract: hand slot assignment."""

import numpy as np
import pytest

from extract import assign_slots


def hand(wrist_x, rest_x=None, seed=0):
    """(21, 3) pixels; wrist at wrist_x, other points around rest_x."""
    pts = np.random.default_rng(seed).random((21, 3), dtype=np.float32) * 50
    pts[1:, 0] += wrist_x if rest_x is None else rest_x
    pts[0, 0] = wrist_x
    return pts


def check(frame, slot0, slot1):
    assert frame.shape == (2, 21, 4) and frame.dtype == np.float32
    for slot, pts in ((0, slot0), (1, slot1)):
        if pts is None:
            assert not frame[slot].any()
        else:
            np.testing.assert_array_equal(frame[slot, :, :3], pts)
            assert (frame[slot, :, 3] == 1).all()


def test_no_hands_is_all_zeros():
    check(assign_slots(np.zeros((0, 21, 3), np.float32), []), None, None)


@pytest.mark.parametrize("labels", [["Right", "Left"], ["Left", "Right"], ["Left", "Left"]])
def test_two_hands_by_wrist_x_whatever_the_labels(labels):
    # On raw frames the person's right hand is on the left of the image.
    right, left = hand(100, seed=1), hand(400, seed=2)
    check(assign_slots(np.stack([right, left]), labels), right, left)
    check(assign_slots(np.stack([left, right]), labels), right, left)


def test_two_hands_use_wrist_not_hand_center():
    # Crossed: wrist further left, fingers further right than the other hand.
    a, b = hand(100, rest_x=500, seed=1), hand(200, rest_x=150, seed=2)
    check(assign_slots(np.stack([b, a]), ["Right", "Left"]), a, b)


def test_two_hands_tie_keeps_detection_order():
    a, b = hand(100, seed=1), hand(100, seed=2)
    check(assign_slots(np.stack([a, b]), ["Left", "Right"]), a, b)


@pytest.mark.parametrize("label, slot", [("Right", 0), ("Left", 1)])
def test_one_hand_by_handedness(label, slot):
    h = hand(300)
    expected = (h, None) if slot == 0 else (None, h)
    check(assign_slots(h[None], [label]), *expected)


def test_more_than_two_hands_raises():
    with pytest.raises(ValueError, match="at most 2"):
        assign_slots(np.stack([hand(1), hand(2), hand(3)]), ["Left"] * 3)
