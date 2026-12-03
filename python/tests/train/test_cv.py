"""Tests for cross-validation by take."""

import pytest
import torch

from signstream.data.labels import LABELS
from signstream.etl.features import N_FEATURES
from signstream.train.cv import cross_validate, read_config, summarize
from signstream.train.fit import Config

C = len(LABELS)


def test_each_fold_is_validated_without_training_on_it():
    # Fold 0 sits in its own clusters: only a model trained on fold 0 gets it right.
    g = torch.Generator().manual_seed(0)
    y = torch.arange(C).repeat(16)
    fold = torch.arange(len(y)) // C % 4
    means = torch.randn(2, C, N_FEATURES, generator=g) * 3
    X = means[(fold == 0).long(), y] + 0.1 * torch.randn(len(y), N_FEATURES, generator=g)
    runs = cross_validate(X, y, fold, Config(hidden=(16,), lr=1e-2, batch_size=32, epochs=10), [0, 1])
    assert [(r["fold"], r["seed"]) for r in runs] == [(k, s) for k in range(4) for s in (0, 1)]
    assert all(sum(map(sum, r["confusion"])) == len(y) // 4 for r in runs)
    assert all(r["best_epoch"] == r["val_loss"].index(min(r["val_loss"])) + 1 for r in runs)
    assert runs[0]["val_loss"] != runs[1]["val_loss"]  # each seed trains its own model
    assert all(r["accuracy"] < 0.5 for r in runs[:2]) and all(r["accuracy"] > 0.9 for r in runs[2:])


def test_summarize():
    runs = [{"accuracy": a, "recall": dict.fromkeys(LABELS, a), "precision": {"idle": 1 - a}}
            for a in (0.8, 0.9, 1.0, 1.0)]
    s = summarize(runs)
    assert s["accuracy"]["mean"] == pytest.approx(0.925) and s["accuracy"]["std"] == pytest.approx(0.0957, abs=1e-4)
    assert s["recall"]["nue"] == s["accuracy"] and s["idle_precision"]["mean"] == pytest.approx(0.075)


def test_read_config_takes_the_first_seed(tmp_path):
    (tmp_path / "config.json").write_text(
        '{"hidden": [8, 4], "dropout": 0.5, "lr": 0.01, "batch_size": 16, "epochs": 7, '
        '"patience": 2, "seeds": [3, 4], "folds": 4}', encoding="utf-8")
    assert read_config(tmp_path) == Config((8, 4), 0.5, 0.01, 16, 7, 2, seed=3)
