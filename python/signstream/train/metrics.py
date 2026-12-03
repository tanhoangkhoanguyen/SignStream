"""Per-frame metrics from a confusion matrix (docs/TRAINING.md, Evaluate)."""

import torch

from signstream.data.labels import LABELS


def confusion(y: torch.Tensor, pred: torch.Tensor) -> torch.Tensor:
    """(C, C) int64 counts, C = len(LABELS): row = true label, column = predicted."""
    c = len(LABELS)
    return torch.bincount(y * c + pred, minlength=c * c).view(c, c)


def scores(cm: torch.Tensor) -> dict:
    """Accuracy, recall and precision per label; nan where a label has no frames.

    Low idle precision = signs missed (predicted idle); low sign precision = false triggers.
    """
    hit = cm.diag().double()
    recall, precision = hit / cm.sum(1), hit / cm.sum(0)
    return {"accuracy": (hit.sum() / cm.sum()).item(),
            "recall": dict(zip(LABELS, recall.tolist())),
            "precision": dict(zip(LABELS, precision.tolist()))}
