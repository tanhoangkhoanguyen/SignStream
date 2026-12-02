"""Tests for the training loop."""

import torch

from signstream.data.labels import LABELS
from signstream.etl.features import N_FEATURES
from signstream.train.fit import Config, class_weights, fit

C = len(LABELS)
SMALL = Config(hidden=(16,), batch_size=32, epochs=20, patience=3)


def clusters(per_class, seed=0, noise=0.1):
    """One Gaussian cluster per label."""
    g = torch.Generator().manual_seed(seed)
    means = torch.randn(C, N_FEATURES, generator=torch.Generator().manual_seed(99))
    y = torch.arange(C).repeat_interleave(per_class)
    return means[y] + noise * torch.randn(len(y), N_FEATURES, generator=g), y


def test_class_weights_give_every_label_the_same_total():
    y = torch.cat([torch.full((n,), c) for c, n in enumerate(range(1, C + 1))])
    totals = class_weights(y) * torch.bincount(y)
    torch.testing.assert_close(totals, torch.full((C,), len(y) / C))


def test_fit_learns():
    X, y = clusters(20)
    model, _ = fit(X, y, SMALL, (X, y))
    assert (model(X).argmax(1) == y).float().mean() > 0.95


def test_same_seed_same_model_other_seed_differs():
    X, y = clusters(20)
    weights = lambda seed: torch.cat([p.flatten() for p in fit(X, y, Config(
        hidden=(16,), batch_size=32, epochs=3, seed=seed), (X, y))[0].state_dict().values()
        if p.is_floating_point()])
    assert torch.equal(weights(0), weights(0)) and not torch.equal(weights(0), weights(1))


def test_early_stopping_keeps_the_best_epoch():
    X, y = clusters(20)
    Xv, yv = X, (y + 1) % C  # wrong labels: val loss rises as the model learns
    model, losses = fit(X, y, SMALL, (Xv, yv))
    best = min(range(len(losses)), key=losses.__getitem__)
    assert len(losses) == best + 1 + SMALL.patience < SMALL.epochs
    with torch.inference_mode():
        val_loss = torch.nn.functional.cross_entropy(model(Xv), yv, weight=class_weights(y))
    assert val_loss.item() == losses[best]


def test_class_weights_let_a_rare_class_be_predicted():
    # Labels 0 and 1 share one cluster, 9:1; idle-like 0 would win every frame unweighted.
    X = torch.randn(400, N_FEATURES, generator=torch.Generator().manual_seed(0))
    y = (torch.arange(400) % 10 == 0).long()
    X, y = torch.cat([X, clusters(2)[0]]), torch.cat([y, clusters(2)[1]])  # all labels present
    model, _ = fit(X, y, SMALL, (X, y))
    assert (model(X[:400]).argmax(1) == 1).float().mean() > 0.2
