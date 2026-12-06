"""C++ vs Python extractor parity (#24): compare two extractions of the same take."""

import numpy as np


def compare(py: np.ndarray, cpp: np.ndarray) -> dict:
    """Two (T, 2, 21, 4) extractions of one video -> agreement counts.

    slots / agree: hand slots in all frames, and those where both say the same
    present or missing. error: mean xy distance (px) over 21 landmarks for each
    hand both found in the same slot. two_hand / swapped: frames where both found
    two hands, and those where the hands sit in opposite slots (#21).
    """
    if len(py) != len(cpp):
        raise ValueError(f"frame count: Python {len(py)}, C++ {len(cpp)}")
    p, c = py[:, :, 0, 3] > 0, cpp[:, :, 0, 3] > 0
    dist = lambda a: np.linalg.norm(a[..., :2] - cpp[..., :2], axis=-1).mean(-1)  # (T, 2)
    err, cross = dist(py), dist(py[:, ::-1])
    two = (p & c).all(1)
    return {"slots": p.size, "agree": int((p == c).sum()), "error": err[p & c],
            "two_hand": int(two.sum()), "swapped": int((cross.sum(1) < err.sum(1))[two].sum())}
