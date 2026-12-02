"""Tests for the MLP classifier."""

import pytest
from torch import nn

from signstream.data.labels import LABELS
from signstream.etl.features import N_FEATURES
from signstream.train.model import mlp


@pytest.mark.parametrize("hidden", [(), (8,), (8, 4)])
def test_layers(hidden):
    model = mlp(hidden, dropout=0.5)
    block = [nn.Linear, nn.BatchNorm1d, nn.ReLU, nn.Dropout]
    assert [type(m) for m in model] == block * len(hidden) + [nn.Linear]
    widths = [N_FEATURES, *hidden, len(LABELS)]
    linears = [m for m in model if isinstance(m, nn.Linear)]
    assert [(m.in_features, m.out_features) for m in linears] == list(zip(widths, widths[1:]))
    assert all(m.p == 0.5 for m in model if isinstance(m, nn.Dropout))

