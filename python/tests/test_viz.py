"""Tests for viz: landmark drawing."""

import numpy as np
from mediapipe.tasks.python.vision import HandLandmarksConnections

from viz import HAND_CONNECTIONS, SLOT_COLORS, draw_hands


def frame_with(slots):
    """(2, 21, 4) frame; the given slots hold a hand spread over a 5x5 grid."""
    frame = np.zeros((2, 21, 4), np.float32)
    grid = np.stack(np.meshgrid(np.arange(5), np.arange(5)), -1).reshape(-1, 2)[:21]
    for slot in slots:
        frame[slot, :, :2] = 20 + grid * 15 + slot * 100
        frame[slot, :, 3] = 1
    return frame


def colors(image):
    return {tuple(c) for c in image.reshape(-1, 3)}


def test_skeleton_matches_mediapipe():
    theirs = HandLandmarksConnections.HAND_CONNECTIONS
    assert sorted(map(sorted, HAND_CONNECTIONS)) == sorted(sorted((c.start, c.end)) for c in theirs)


def test_each_slot_drawn_at_its_points_in_its_color():
    image = np.zeros((240, 320, 3), np.uint8)
    frame = frame_with([0, 1])
    draw_hands(image, frame)
    for slot, color in enumerate(SLOT_COLORS):
        for x, y in frame[slot, :, :2].astype(int):
            assert tuple(image[y, x]) == color


def test_missing_hand_is_not_drawn():
    image = np.zeros((240, 320, 3), np.uint8)
    draw_hands(image, frame_with([1]))
    assert SLOT_COLORS[1] in colors(image) and SLOT_COLORS[0] not in colors(image)
    blank = np.zeros_like(image)
    draw_hands(blank, frame_with([]))
    assert not blank.any()
