"""Annotated frames for manual cleaning (docs/TRAINING.md, Clean)."""

import cv2
import numpy as np

# MediaPipe hand skeleton: thumb, 4 fingers, then the palm.
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (9, 10), (10, 11), (11, 12),
    (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
)
SLOT_COLORS = ((0, 0, 255), (255, 128, 0))  # BGR: slot 0 (right) red, slot 1 (left) blue


def draw_hands(image: np.ndarray, frame: np.ndarray) -> None:
    """Draw the present hands of a (2, 21, 4) frame onto a BGR image, in place."""
    for hand, color in zip(frame, SLOT_COLORS):
        if hand[0, 3] == 0:
            continue
        pts = np.rint(hand[:, :2]).astype(np.int32)
        for a, b in HAND_CONNECTIONS:
            cv2.line(image, pts[a], pts[b], color, 1, cv2.LINE_AA)
        for p in pts:
            cv2.circle(image, p, 3, color, -1)
