"""Landmark storage: .npy shards + index.csv (see docs/FORMAT.md, Storage)."""

import csv
import os
from pathlib import Path

import numpy as np

from signstream.paths import ROOT

LANDMARKS_DIR = ROOT / "data" / "landmarks"
FRAME_SHAPE = (2, 21, 4)
SHARD_BYTES = 64 * 2**20  # FORMAT.md: at most 64 MB per shard
INDEX_COLUMNS = ("take_id", "shard", "offset", "length")


class ShardWriter:
    """Pack takes into shards of whole takes, then write index.csv.

    Use as a context manager: the index is written last, and only if no error
    occurred, so a crashed run never leaves an index pointing at missing data.
    """

    def __init__(self, out_dir: Path, shard_bytes: int = SHARD_BYTES):
        if (out_dir / "index.csv").exists() or any(out_dir.glob("shard_*.npy")):
            raise FileExistsError(f"{out_dir} already has landmarks; delete it first")
        out_dir.mkdir(parents=True, exist_ok=True)
        self.out_dir = out_dir
        # One reused buffer: no per-take allocation, no concatenate copy.
        self._buf = np.empty((shard_bytes // (4 * np.prod(FRAME_SHAPE)), *FRAME_SHAPE), np.float32)
        self._n, self._shard, self._rows, self._ids = 0, 0, [], set()

    def add(self, take_id: str, frames: np.ndarray) -> None:
        if frames.shape[1:] != FRAME_SHAPE or frames.dtype != np.float32:
            raise ValueError(f"{take_id}: expected float32 (T, 2, 21, 4), got "
                             f"{frames.dtype} {frames.shape}")
        if len(frames) > len(self._buf):
            raise ValueError(f"{take_id}: {len(frames)} frames do not fit in one shard")
        if take_id in self._ids:
            raise ValueError(f"duplicate take_id {take_id}")
        if self._n + len(frames) > len(self._buf):
            self._flush()
        self._ids.add(take_id)
        self._rows.append((take_id, self._name(), self._n, len(frames)))
        self._buf[self._n:self._n + len(frames)] = frames
        self._n += len(frames)

    def _name(self) -> str:
        return f"shard_{self._shard:03d}.npy"

    def _flush(self) -> None:
        if self._n:
            _atomic(self.out_dir / self._name(), lambda f: np.save(f, self._buf[:self._n]))
            self._n, self._shard = 0, self._shard + 1

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *_):
        if exc_type is None:
            self._flush()
            _atomic(self.out_dir / "index.csv",
                    lambda f: csv.writer(f).writerows([INDEX_COLUMNS, *self._rows]), text=True)


def _atomic(path: Path, write, text: bool = False) -> None:
    """Write via a temp file and rename, so readers never see a partial file."""
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") if text else tmp.open("wb") as f:
        write(f)
    os.replace(tmp, path)


class LandmarkStore:
    """Read takes by take_id. The index is read once; each shard is
    memory-mapped on first use, so loading a take reads only its frames."""

    def __init__(self, root: Path = LANDMARKS_DIR):
        with (root / "index.csv").open(newline="", encoding="utf-8") as f:
            self.index = {r["take_id"]: (r["shard"], int(r["offset"]), int(r["length"]))
                          for r in csv.DictReader(f)}
        self._root, self._shards = root, {}

    def load_take(self, take_id: str) -> np.ndarray:
        """(T, 2, 21, 4) float32, a copy (safe to modify)."""
        shard, offset, length = self.index[take_id]
        if shard not in self._shards:
            self._shards[shard] = np.load(self._root / shard, mmap_mode="r")
        return np.array(self._shards[shard][offset:offset + length])
