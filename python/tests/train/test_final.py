"""Tests for the final model: predictions, train then test once."""

import numpy as np
import torch

from signstream.data.labels import LABELS
from signstream.etl.features import N_FEATURES
from signstream.etl.shards import ShardWriter
from signstream.train import final
from signstream.train.final import predict, train_and_test
from signstream.train.fit import Config
from signstream.train.model import mlp

NUE, IDLE = LABELS.index("nue"), LABELS.index("idle")


def always_nue() -> torch.nn.Module:
    model = mlp((), 0).eval()
    with torch.no_grad():
        model[0].weight.zero_()
        model[0].bias.copy_(torch.arange(len(LABELS)) == NUE)
    return model


def test_frames_without_hands_are_idle_others_go_to_the_model():
    model = always_nue()
    X = torch.zeros(3, N_FEATURES)
    X[1, 3] = 1  # one hand present
    assert predict(model, X).tolist() == [LABELS.index("idle"), LABELS.index("nue"), LABELS.index("idle")]


def test_train_and_test_fits_clean_train_and_val_then_tests_test_clean_and_raw(tmp_path, monkeypatch):
    rows = []
    with ShardWriter(tmp_path / "landmarks") as w:
        for split, n in (("train", 4), ("val", 3), ("test", 2)):
            for label in ("nue", "idle"):
                frames = np.ones((n, 2, 21, 4), np.float32)
                frames[..., :3] = np.arange(n * 2 * 21 * 3).reshape(n, 2, 21, 3) % 97
                frames[0] = 0  # no hands: clean drops it in nue, keeps it in idle
                w.add(f"{label}/{split}", frames)
                rows.append({"take_id": f"{label}/{split}", "label": label, "split": split})
    fits = []

    def fake_fit(X, y, cfg, val):
        fits.append((len(X), len(val[0])))
        return always_nue(), [3.0, 1.0, 2.0]

    monkeypatch.setattr(final, "fit", fake_fit)
    _, result = train_and_test(rows, Config(seed=7), tmp_path / "landmarks", tmp_path / "review")
    assert fits == [(3 + 4, 2 + 3)]
    assert (result["seed"], result["best_epoch"], result["val_loss"]) == (7, 2, [3.0, 1.0, 2.0])
    def cm(*frames):  # (true, predicted) per frame
        m = [[0] * len(LABELS) for _ in LABELS]
        for true, predicted in frames:
            m[true][predicted] += 1
        return m

    # always nue, but frames without hands are idle
    assert result["clean"]["frames"] == 3
    assert result["clean"]["confusion"] == cm((NUE, NUE), (IDLE, IDLE), (IDLE, NUE))
    assert result["raw"]["frames"] == 4
    assert result["raw"]["confusion"] == cm((NUE, IDLE), (NUE, NUE), (IDLE, IDLE), (IDLE, NUE))
