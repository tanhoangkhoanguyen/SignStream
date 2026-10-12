"""Per-frame training samples from landmark shards (see docs/TRAINING.md, Clean)."""

import numpy as np

from labels import LABELS

# Hand slots each sign needs (FORMAT.md: slot 0 = right hand). idle needs none.
REQUIRED_SLOTS = {label: [0, 1] for label in LABELS} | {"unlimited_void": [0], "idle": []}


def keep_frames(frames: np.ndarray, label: str) -> np.ndarray:
    """(T, 2, 21, 4) take -> (T,) bool: frames that show every hand the sign needs."""
    return frames[:, REQUIRED_SLOTS[label], 0, 3].all(axis=1)
