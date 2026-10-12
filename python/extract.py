"""Python reference extractor: video -> (T, 2, 21, 4) landmarks (see docs/FORMAT.md).

Used for the baseline benchmark and the C++ parity test; training data comes
from the C++ extractor.
"""

import numpy as np


def assign_slots(points: np.ndarray, handedness: list[str]) -> np.ndarray:
    """Detected hands -> one (2, 21, 4) frame. Slot 0 = right hand, 1 = left.

    points: (n, 21, 3) pixels, n <= 2. handedness: MediaPipe label per hand.
    Two hands: smaller wrist x -> slot 0 (ties keep detection order).
    One hand: by handedness.
    """
    if len(points) == 2:
        slots = (0, 1) if points[0, 0, 0] <= points[1, 0, 0] else (1, 0)
    elif len(points) == 1:
        slots = (0,) if handedness[0] == "Right" else (1,)
    elif len(points) == 0:
        slots = ()
    else:
        raise ValueError(f"expected at most 2 hands, got {len(points)}")
    frame = np.zeros((2, 21, 4), np.float32)
    for hand, slot in zip(points, slots):
        frame[slot, :, :3] = hand
        frame[slot, :, 3] = 1
    return frame
