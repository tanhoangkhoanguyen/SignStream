"""Tests for dataset: frame filter by required hands, loading a split, batching."""

import csv

import numpy as np
import pytest
import torch

from dataset import REQUIRED_SLOTS, batches, keep_frames, load_split
from features import N_FEATURES, normalize
from labels import LABELS
from shards import ShardWriter

# One frame per hand combination: (slot 0 = right, slot 1 = left) present.
COMBOS = [(0, 0), (1, 0), (0, 1), (1, 1)]


def take(combos=COMBOS):
    frames = np.zeros((len(combos), 2, 21, 4), np.float32)
    for t, present in enumerate(combos):
        for slot, p in enumerate(present):
            frames[t, slot, :, :3] = 7  # non-zero points must not count as presence
            frames[t, slot, :, 3] = p
    return frames


@pytest.mark.parametrize("label, kept", [
    ("unlimited_void", [False, True, False, True]),  # right hand, left optional
    ("nue", [False, False, False, True]),            # both hands
    ("idle", [True, True, True, True]),              # everything, even no hands
])
def test_keep_frames(label, kept):
    np.testing.assert_array_equal(keep_frames(take(), label), kept)


def test_every_label_has_a_rule_and_other_signs_need_both_hands():
    assert REQUIRED_SLOTS.keys() == set(LABELS)
    for label in set(LABELS) - {"unlimited_void", "idle"}:
        assert REQUIRED_SLOTS[label] == [0, 1]


def test_empty_take():
    assert keep_frames(take([]), "nue").shape == (0,)


@pytest.fixture
def data(tmp_path):
    """Shards + manifest: three nue takes (one per split) and one idle take."""
    rng = np.random.default_rng(0)
    takes = {}  # take_id -> (label, split, frames)
    for i, (label, split) in enumerate([("nue", "train"), ("nue", "val"),
                                        ("nue", "test"), ("idle", "train")]):
        frames = take([(1, 1)] * (3 + i))
        frames[..., :3] = rng.random(frames[..., :3].shape) * 300
        frames[0, 1] = 0  # first frame: left hand missing
        takes[f"self/{label}/s1_{i:03d}"] = (label, split, frames)
    with ShardWriter(tmp_path / "landmarks") as w:
        for take_id, (_, _, frames) in takes.items():
            w.add(take_id, frames)
    with (tmp_path / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        out = csv.writer(f)
        out.writerow(["take_id", "label", "split"])
        out.writerows([t, label, split] for t, (label, split, _) in takes.items())
    return tmp_path, takes


def test_load_split_keeps_needed_frames_in_manifest_order(data):
    root, takes = data
    X, y = load_split("train", root / "manifest.csv", root / "landmarks")
    nue, idle = takes["self/nue/s1_000"][2], takes["self/idle/s1_003"][2]
    expected = np.concatenate([normalize(nue[1:]), normalize(idle)])  # nue drops frame 0
    assert X.dtype == torch.float32 and y.dtype == torch.int64
    np.testing.assert_array_equal(X.numpy(), expected)
    np.testing.assert_array_equal(y.numpy(), [LABELS.index("nue")] * 2 + [LABELS.index("idle")] * 6)


@pytest.mark.parametrize("split, take_id", [("val", "self/nue/s1_001"), ("test", "self/nue/s1_002")])
def test_load_split_only_takes_of_that_split(data, split, take_id):
    root, takes = data
    X, _ = load_split(split, root / "manifest.csv", root / "landmarks")
    np.testing.assert_array_equal(X.numpy(), normalize(takes[take_id][2][1:]))


def test_load_split_empty(data):
    root, _ = data
    X, y = load_split("missing", root / "manifest.csv", root / "landmarks")
    assert X.shape == (0, N_FEATURES) and y.shape == (0,)


def samples(n=10):
    """X row i is all i, y[i] = i, so a batch shows which samples it holds."""
    return torch.arange(n, dtype=torch.float32)[:, None].expand(n, N_FEATURES), torch.arange(n)


def test_batches_shape_and_order():
    X, y = samples()
    out = list(batches(X, y, 4))
    assert [tuple(xb.shape) for xb, _ in out] == [(4, N_FEATURES), (4, N_FEATURES), (2, N_FEATURES)]
    assert torch.cat([yb for _, yb in out]).tolist() == list(range(10))


def test_shuffled_batches_cover_each_sample_once_and_keep_pairs():
    X, y = samples()
    out = list(batches(X, y, 3, shuffle=True, generator=torch.Generator().manual_seed(0)))
    for xb, yb in out:
        assert (xb == yb[:, None]).all()  # X and y rows stay matched
    order = torch.cat([yb for _, yb in out]).tolist()
    assert sorted(order) == list(range(10)) and order != list(range(10))


def test_shuffle_is_reproducible_with_a_seed():
    X, y = samples()
    run = lambda: [yb.tolist() for _, yb in
                   batches(X, y, 3, shuffle=True, generator=torch.Generator().manual_seed(1))]
    assert run() == run()
