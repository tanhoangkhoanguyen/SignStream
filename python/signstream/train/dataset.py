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


def read_manifest(manifest: Path = MANIFEST) -> list[dict]:
    with manifest.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_takes(rows: list[dict], landmarks: Path = LANDMARKS_DIR, review_dir: Path = REVIEW_DIR,
               clean: bool = True) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Kept frames of the given takes, normalized once, in row order.

    Returns X (N, 170) float32, y (N,) int64 = index in LABELS, take (N,) int64 =
    index in rows. Kept = has the hands the sign needs and, for exported takes,
    its review image was not deleted; clean=False keeps every frame (raw). A
    take may keep no frame (a flow that never finds its hands). One sample = one frame.
    """
    store = LandmarkStore(landmarks)
    reviewed = reviewed_frames(review_dir) if clean else {}
    xs, counts = [np.empty((0, N_FEATURES), np.float32)], []
    for r in rows:
        frames = store.load_take(r["take_id"])
        keep = keep_frames(frames, r["label"]) if clean else slice(None)
        if r["take_id"] in reviewed:
            keep &= np.isin(np.arange(len(frames)), reviewed[r["take_id"]])
        kept = frames[keep]
        xs.append(normalize(kept) if len(kept) else xs[0])
        counts.append(len(xs[-1]))
    take = np.repeat(np.arange(len(rows)), counts)
    y = np.array([LABELS.index(r["label"]) for r in rows], np.int64)[take]
    return torch.from_numpy(np.concatenate(xs)), torch.from_numpy(y), torch.from_numpy(take)


def cv_folds(rows: list[dict], k: int = 4) -> torch.Tensor:
    """Fold of each take for k-fold CV by take: (len(rows),) int64.

    Val takes -> fold 0, so fold 0 is the manifest's val split. Each label's train
    takes -> folds 1..k-1 in turn. Test takes are refused: they stay out of CV.
    """
    fold, seen = [], {}
    for r in rows:
        if r["split"] == "val":
            fold.append(0)
        elif r["split"] == "train":
            n = seen.get(r["label"], 0)
            seen[r["label"]] = n + 1
            fold.append(1 + n % (k - 1))
        else:
            raise ValueError(f"{r['take_id']}: {r['split']} take in CV")
    return torch.tensor(fold, dtype=torch.int64)


def batches(X: torch.Tensor, y: torch.Tensor, batch_size: int, shuffle: bool = False,
            generator: torch.Generator | None = None):
    """Yield (X[idx], y[idx]) per batch, every sample once; the last batch may be smaller.

    One gather per batch instead of a DataLoader collating samples one by one.
    """
    order = torch.randperm(len(X), generator=generator) if shuffle else torch.arange(len(X))
    for idx in order.split(batch_size):
        yield X[idx], y[idx]
