"""Write golden normalize() input/output; the C++ normalize must match them.

    uv run python python/tests/golden/make_golden.py

Re-run only when the normalization in docs/FORMAT.md changes; commit both files.
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))  # python/, for `features`
from features import normalize  # noqa: E402


def hand(rng, x0, y0, w, h):
    """21 random points in [x0, x0+w] x [y0, y0+h] pixels, presence 1."""
    pts = np.zeros((21, 4), np.float32)
    pts[:, 0] = x0 + rng.random(21) * w
    pts[:, 1] = y0 + rng.random(21) * h
    pts[:, 2] = rng.normal(0, 0.1 * max(w, h), 21)
    pts[:, 3] = 1
    return pts


def golden_input() -> np.ndarray:
    """One frame per case in FORMAT.md, then random two-hand frames."""
    rng = np.random.default_rng(0)
    pairs = [
        (hand(rng, 150, 210, 110, 80), hand(rng, 330, 200, 90, 120)),  # two hands
        (hand(rng, 330, 200, 90, 120), hand(rng, 150, 210, 110, 80)),  # crossed: dx < 0
        (hand(rng, 150, 210, 110, 80), None),  # right hand only
        (None, hand(rng, 330, 200, 90, 120)),  # left hand only
        (None, None),  # no hands
        (hand(rng, 50, 50, 0.5, 0.4), hand(rng, 330, 200, 90, 120)),  # box < 1 px
        (hand(rng, -20, 400, 70, 100), hand(rng, 600, -10, 60, 60)),  # partly out of frame
    ]
    pairs += [(hand(rng, *rng.uniform(0, 500, 2), *rng.uniform(20, 200, 2)),
               hand(rng, *rng.uniform(0, 500, 2), *rng.uniform(20, 200, 2)))
              for _ in range(9)]
    out = np.zeros((len(pairs), 2, 21, 4), np.float32)
    for t, pair in enumerate(pairs):
        for s, h in enumerate(pair):
            if h is not None:
                out[t, s] = h
    return out


if __name__ == "__main__":
    x = golden_input()
    np.save(HERE / "normalize_in.npy", x)
    np.save(HERE / "normalize_out.npy", normalize(x))
    print(f"wrote {len(x)} frames to {HERE}")
