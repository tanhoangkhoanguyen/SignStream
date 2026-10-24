"""Tests for shards: packing takes into shards, the index, and reading back."""

import csv

import numpy as np
import pytest

from signstream.etl import shards
from signstream.etl.shards import INDEX_COLUMNS, LandmarkStore, ShardWriter

FRAME_BYTES = 2 * 21 * 4 * 4


def take(n, seed=0):
    return np.random.default_rng(seed).random((n, 2, 21, 4), dtype=np.float32)


def read_index(d):
    with (d / "index.csv").open(newline="", encoding="utf-8") as f:
        return list(csv.reader(f))


def test_writes_takes_and_index(tmp_path):
    a, b = take(5, 1), take(3, 2)
    with ShardWriter(tmp_path) as w:
        w.add("self/nue/s1_001", a)
        w.add("self/idle/s1_001", b)
    rows = read_index(tmp_path)
    assert rows == [list(INDEX_COLUMNS), ["self/nue/s1_001", "shard_000.npy", "0", "5"],
                    ["self/idle/s1_001", "shard_000.npy", "5", "3"]]
    np.testing.assert_array_equal(np.load(tmp_path / "shard_000.npy"), np.concatenate([a, b]))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["index.csv", "shard_000.npy"]


def test_shards_hold_whole_takes_under_the_cap(tmp_path):
    # Cap 10 frames: 4+6 and 1+9 fill a shard exactly; 1+10 would be one too many.
    lengths = [4, 6, 1, 9, 1, 10]
    with ShardWriter(tmp_path, shard_bytes=10 * FRAME_BYTES) as w:
        for i, n in enumerate(lengths):
            w.add(f"t{i}", take(n, i))
    rows = read_index(tmp_path)[1:]
    assert [(r[1], int(r[2])) for r in rows] == [
        ("shard_000.npy", 0), ("shard_000.npy", 4), ("shard_001.npy", 0),
        ("shard_001.npy", 1), ("shard_002.npy", 0), ("shard_003.npy", 0)]
    for i, (_, name, offset, length) in enumerate(rows):
        shard = np.load(tmp_path / name)
        assert len(shard) <= 10
        got = shard[int(offset):int(offset) + int(length)]
        np.testing.assert_array_equal(got, take(lengths[i], i))


@pytest.mark.parametrize("frames, match", [
    (take(11), "do not fit"),
    (take(3).astype(np.float64), "float32"),
    (take(3)[:, :1], "float32"),
])
def test_rejects_bad_takes(tmp_path, frames, match):
    with pytest.raises(ValueError, match=match), ShardWriter(tmp_path, 10 * FRAME_BYTES) as w:
        w.add("t", frames)


def test_rejects_duplicate_take_id(tmp_path):
    with pytest.raises(ValueError, match="duplicate"), ShardWriter(tmp_path) as w:
        w.add("t", take(2))
        w.add("t", take(2))


def test_error_leaves_no_index(tmp_path):
    with pytest.raises(RuntimeError), ShardWriter(tmp_path) as w:
        w.add("t", take(2))
        raise RuntimeError("extractor crashed")
    assert not (tmp_path / "index.csv").exists()


def test_refuses_to_overwrite(tmp_path):
    with ShardWriter(tmp_path) as w:
        w.add("t", take(2))
    with pytest.raises(FileExistsError):
        ShardWriter(tmp_path)


# --- LandmarkStore ---------------------------------------------------------


def test_round_trip_across_shards(tmp_path):
    takes = {f"self/nue/s1_{i:03d}": take(n, i) for i, n in enumerate([4, 6, 1, 9, 3])}
    with ShardWriter(tmp_path, shard_bytes=10 * FRAME_BYTES) as w:
        for take_id, frames in takes.items():
            w.add(take_id, frames)
    store = LandmarkStore(tmp_path)
    assert list(store.index) == list(takes)
    for take_id, frames in takes.items():
        got = store.load_take(take_id)
        np.testing.assert_array_equal(got, frames)
        assert got.dtype == np.float32 and type(got) is np.ndarray  # a copy, not a memmap


def test_each_shard_opened_once(tmp_path, monkeypatch):
    with ShardWriter(tmp_path) as w:
        for i in range(5):
            w.add(f"t{i}", take(2, i))
    opened = []
    real_load = np.load
    monkeypatch.setattr(shards.np, "load", lambda p, **kw: opened.append(p) or real_load(p, **kw))
    store = LandmarkStore(tmp_path)
    for i in range(5):
        store.load_take(f"t{i}")
    assert len(opened) == 1


def test_unknown_take_id_raises(tmp_path):
    with ShardWriter(tmp_path) as w:
        w.add("t", take(2))
    with pytest.raises(KeyError):
        LandmarkStore(tmp_path).load_take("missing")
