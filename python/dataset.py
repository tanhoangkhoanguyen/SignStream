"""Per-frame training samples from landmark shards (see docs/TRAINING.md, Clean)."""

import csv
from pathlib import Path

import numpy as np
import torch

from build_manifest import MANIFEST
from features import N_FEATURES, normalize
from labels import LABELS
from shards import LANDMARKS_DIR, LandmarkStore

# Hand slots each sign needs (FORMAT.md: slot 0 = right hand). idle needs none.
REQUIRED_SLOTS = {label: [0, 1] for label in LABELS} | {"unlimited_void": [0], "idle": []}


def keep_frames(frames: np.ndarray, label: str) -> np.ndarray:
    """(T, 2, 21, 4) take -> (T,) bool: frames that show every hand the sign needs."""
    return frames[:, REQUIRED_SLOTS[label], 0, 3].all(axis=1)


def load_split(split: str, manifest: Path = MANIFEST,
               landmarks: Path = LANDMARKS_DIR) -> tuple[torch.Tensor, torch.Tensor]:
    """Kept frames of one split, normalized once: X (N, 170) float32, y (N,) int64.

    One sample = one frame. Takes come in manifest order; y is the index in LABELS.
    """
    with manifest.open(newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == split]
    store = LandmarkStore(landmarks)
    xs, ys = [np.empty((0, N_FEATURES), np.float32)], [np.empty(0, np.int64)]
    for r in rows:
        frames = store.load_take(r["take_id"])
        frames = frames[keep_frames(frames, r["label"])]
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
