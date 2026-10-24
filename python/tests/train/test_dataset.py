"""Tests for dataset: loading a split, manual cleaning, batching."""

import csv

import numpy as np
import pytest
import torch

from signstream.data.clean import EXPORTED, image_path
from signstream.data.labels import LABELS
from signstream.etl.features import N_FEATURES, normalize
from signstream.etl.shards import ShardWriter
from signstream.train.dataset import batches, load_split

@pytest.fixture
def data(tmp_path):
    """Shards + manifest: three nue takes (one per split) and one idle take."""
    rng = np.random.default_rng(0)
    takes = {}  # take_id -> (label, split, frames)
    for i, (label, split) in enumerate([("nue", "train"), ("nue", "val"),
                                        ("nue", "test"), ("idle", "train")]):
        frames = np.ones((3 + i, 2, 21, 4), np.float32)  # both hands present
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


def paths(root):
    return root / "manifest.csv", root / "landmarks", root / "review"


def test_load_split_keeps_needed_frames_in_manifest_order(data):
    root, takes = data
    X, y = load_split("train", *paths(root))
    nue, idle = takes["self/nue/s1_000"][2], takes["self/idle/s1_003"][2]
    expected = np.concatenate([normalize(nue[1:]), normalize(idle)])  # nue drops frame 0
    assert X.dtype == torch.float32 and y.dtype == torch.int64
    np.testing.assert_array_equal(X.numpy(), expected)
    np.testing.assert_array_equal(y.numpy(), [LABELS.index("nue")] * 2 + [LABELS.index("idle")] * 6)


@pytest.mark.parametrize("split, take_id", [("val", "self/nue/s1_001"), ("test", "self/nue/s1_002")])
def test_load_split_only_takes_of_that_split(data, split, take_id):
    root, takes = data
    X, _ = load_split(split, *paths(root))
    np.testing.assert_array_equal(X.numpy(), normalize(takes[take_id][2][1:]))


def test_load_split_empty(data):
    root, _ = data
    X, y = load_split("missing", *paths(root))
    assert X.shape == (0, N_FEATURES) and y.shape == (0,)


def test_load_split_drops_deleted_images_of_exported_takes_only(data):
    root, takes = data
    review = root / "review"
    nue, idle = "self/nue/s1_000", "self/idle/s1_003"
    for i in (1, 2):  # nue frame 0 never exported (no left hand); frame 1 deleted
        image_path(review, nue, i).parent.mkdir(parents=True, exist_ok=True)
        image_path(review, nue, i).touch()
    image_path(review, nue, 1).unlink()
    (review / EXPORTED).write_text(nue + "\n", encoding="utf-8")  # idle not exported
    X, _ = load_split("train", *paths(root))
    expected = np.concatenate([normalize(takes[nue][2][[2]]), normalize(takes[idle][2])])
    np.testing.assert_array_equal(X.numpy(), expected)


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
