"""Model input from raw landmarks (see docs/FORMAT.md, Normalization)."""

import numpy as np

BOX_MARGIN = 1.2  # box side = 1.2 x the hand's longer side
N_FEATURES = 2 * 21 * 4 + 2  # both hands + wrist vector = 170


def hand_boxes(frames: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Square box per hand: corner (T, 2, 2), side (T, 2), valid (T, 2).

    A hand is valid if present and its box is at least 1 px. Invalid hands get
    side 1 so callers can divide without checks.
    """
    xy = frames[..., :2]
    lo, hi = xy.min(axis=2), xy.max(axis=2)
    side = BOX_MARGIN * (hi - lo).max(axis=-1)
    valid = (frames[..., 0, 3] > 0) & (side >= 1)
    side = np.where(valid, side, 1)
    corner = (lo + hi) / 2 - side[..., None] / 2  # box centered on the hand
    return corner, side, valid


def normalize_hands(frames: np.ndarray, boxes) -> np.ndarray:
    """(T, 2, 21, 4) raw pixels -> each hand in its own box, x, y in [0, 1].

    z is scaled like x, y. Invalid hands are all zeros.
    """
    corner, side, valid = boxes
    out = np.empty_like(frames)
    out[..., :2] = (frames[..., :2] - corner[:, :, None]) / side[..., None, None]
    out[..., 2] = frames[..., 2] / side[..., None]
    out[..., 3] = 1
    out *= valid[..., None, None]
    return out


def wrist_vector(frames: np.ndarray, boxes) -> np.ndarray:
    """(T, 2): (wrist 1 - wrist 0) / mean box side; (0, 0) unless both hands valid."""
    _, side, valid = boxes
    d = (frames[:, 1, 0, :2] - frames[:, 0, 0, :2]) / side.mean(axis=1, keepdims=True)
    return d * valid.all(axis=1, keepdims=True)


def normalize(frames: np.ndarray) -> np.ndarray:
    """(T, 2, 21, 4) raw pixels -> (T, 170) model input."""
    boxes = hand_boxes(frames)
    hands = normalize_hands(frames, boxes).reshape(len(frames), -1)
    return np.concatenate([hands, wrist_vector(frames, boxes)], axis=1)
