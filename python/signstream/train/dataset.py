"""Per-frame training samples from landmark shards."""

import csv
from pathlib import Path

import numpy as np
import torch

from signstream.data.build_manifest import MANIFEST
from signstream.data.clean import REVIEW_DIR, keep_frames, reviewed_frames
from signstream.data.labels import LABELS
from signstream.etl.features import N_FEATURES, normalize
from signstream.etl.shards import LANDMARKS_DIR, LandmarkStore


def load_split(split: str, manifest: Path = MANIFEST,
               landmarks: Path = LANDMARKS_DIR,
               review_dir: Path = REVIEW_DIR) -> tuple[torch.Tensor, torch.Tensor]:
    """Kept frames of one split, normalized once: X (N, 170) float32, y (N,) int64.

    Kept = has the hands the sign needs and, for exported takes, its review image
    was not deleted. One sample = one frame. Takes come in manifest order; y is
    the index in LABELS.
    """
    with manifest.open(newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == split]
    store, reviewed = LandmarkStore(landmarks), reviewed_frames(review_dir)
    xs, ys = [np.empty((0, N_FEATURES), np.float32)], [np.empty(0, np.int64)]
    for r in rows:
        frames = store.load_take(r["take_id"])
        keep = keep_frames(frames, r["label"])
        if r["take_id"] in reviewed:
            keep &= np.isin(np.arange(len(frames)), reviewed[r["take_id"]])
        frames = frames[keep]
        xs.append(normalize(frames))
        ys.append(np.full(len(frames), LABELS.index(r["label"]), np.int64))
    return torch.from_numpy(np.concatenate(xs)), torch.from_numpy(np.concatenate(ys))


def batches(X: torch.Tensor, y: torch.Tensor, batch_size: int, shuffle: bool = False,
            generator: torch.Generator | None = None):
    """Yield (X[idx], y[idx]) per batch, every sample once; the last batch may be smaller.

    One gather per batch instead of a DataLoader collating samples one by one.
    """
    order = torch.randperm(len(X), generator=generator) if shuffle else torch.arange(len(X))
    for idx in order.split(batch_size):
        yield X[idx], y[idx]
