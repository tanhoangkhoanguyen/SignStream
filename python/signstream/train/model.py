"""Per-frame classifier (docs/TRAINING.md, Model)."""

from torch import nn

from signstream.data.labels import LABELS
from signstream.etl.features import N_FEATURES


def mlp(hidden: tuple[int, ...] = (256, 128), dropout: float = 0.2) -> nn.Sequential:
    """170 features -> logits over LABELS (idle = the "none" class).

    Each hidden layer: Linear, BatchNorm, ReLU, Dropout. The Linear has no bias:
    BatchNorm's shift replaces it.
    """
    layers, width = [], N_FEATURES
    for h in hidden:
        layers += [nn.Linear(width, h, bias=False), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
        width = h
    layers.append(nn.Linear(width, len(LABELS)))
    return nn.Sequential(*layers)
