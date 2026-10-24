"""Frame cleaning (docs/TRAINING.md, Clean): automatic hand filter, manual review images."""

from pathlib import Path

import numpy as np

from signstream.data.labels import LABELS
from signstream.paths import ROOT

# Hand slots each sign needs (FORMAT.md: slot 0 = right hand). idle needs none.
REQUIRED_SLOTS = {label: [0, 1] for label in LABELS} | {"unlimited_void": [0], "idle": []}

REVIEW_DIR = ROOT / "data" / "review"
EXPORTED = "exported.txt"  # take_ids already exported, one per line


def keep_frames(frames: np.ndarray, label: str) -> np.ndarray:
    """(T, 2, 21, 4) take -> (T,) bool: frames that show every hand the sign needs."""
    return frames[:, REQUIRED_SLOTS[label], 0, 3].all(axis=1)


def image_path(review_dir: Path, take_id: str, i: int) -> Path:
    return review_dir / f"{take_id}_{i:05d}.jpg"


def reviewed_frames(review_dir: Path) -> dict[str, list[int]]:
    """{take_id: frames whose image is still there}, for exported takes only.

    Takes not exported yet are absent, so they are not cleaned by hand. One walk
    over review_dir instead of one file check per frame.
    """
    done = review_dir / EXPORTED
    if not done.is_file():
        return {}
    kept = {take_id: [] for take_id in done.read_text(encoding="utf-8").split()}
    for path in review_dir.rglob("*.jpg"):
        take_id, _, i = path.relative_to(review_dir).as_posix().removesuffix(".jpg").rpartition("_")
        if take_id in kept:
            kept[take_id].append(int(i))
    return kept
