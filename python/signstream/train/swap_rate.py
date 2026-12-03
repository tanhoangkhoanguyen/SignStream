"""Hand-slot swap report (docs/TRAINING.md, Hand slot swap rate): python -m signstream.train.swap_rate.

Per label and split, on raw frames:
- swap: share of consecutive two-hand frame pairs where the hands traded slots
  (each hand is nearer, by centroid, to the other slot in the previous frame);
- wrong hand: for signs that need slot 0 only, share of one-hand frames in slot 1.
"""

import sys
from collections import defaultdict

import numpy as np

from signstream.data.clean import REQUIRED_SLOTS
from signstream.etl.shards import LandmarkStore
from signstream.train.dataset import read_manifest


def swaps(frames: np.ndarray) -> tuple[int, int]:
    """(T, 2, 21, 4) take -> (swapped pairs, consecutive two-hand pairs)."""
    both = (frames[:, :, 0, 3] > 0).all(1)
    pair = both[1:] & both[:-1]
    c = frames[..., :2].mean(2)  # (T, 2, 2) hand centroids
    now, prev = c[1:][pair], c[:-1][pair]
    dist = lambda a, b: np.linalg.norm(now[:, a] - prev[:, b], axis=1)
    return int((dist(0, 1) + dist(1, 0) < dist(0, 0) + dist(1, 1)).sum()), int(pair.sum())


def wrong_hand(frames: np.ndarray) -> tuple[int, int]:
    """(T, 2, 21, 4) take -> (one-hand frames in slot 1, one-hand frames)."""
    present = frames[:, :, 0, 3] > 0
    one = present.sum(1) == 1
    return int((one & present[:, 1]).sum()), int(one.sum())


def main() -> int:
    store, counts = LandmarkStore(), defaultdict(lambda: np.zeros(4, np.int64))
    for r in read_manifest():
        frames = store.load_take(r["take_id"])
        right_only = REQUIRED_SLOTS[r["label"]] == [0]
        counts[r["label"], r["split"]] += (*swaps(frames), *(wrong_hand(frames) if right_only else (0, 0)))
    pct = lambda k, n: f"{100 * k / n:5.2f}% of {n:5d}" if n else "-"
    print(f"{'label':28s} {'split':5s} {'swap':>15s}  {'wrong hand':>15s}")
    for (label, split), (s, n, w, m) in sorted(counts.items()):
        print(f"{label:28s} {split:5s} {pct(s, n):>15s}  {pct(w, m):>15s}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
