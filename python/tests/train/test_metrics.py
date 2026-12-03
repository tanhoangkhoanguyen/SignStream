"""Tests for per-frame metrics."""

import math

import torch

from signstream.data.labels import LABELS
from signstream.train.metrics import confusion, scores

NUE, YUTA, IDLE = (LABELS.index(l) for l in ("nue", "yuta", "idle"))


def test_confusion_rows_are_true_columns_predicted():
    cm = confusion(torch.tensor([NUE, NUE, IDLE]), torch.tensor([NUE, IDLE, IDLE]))
    assert cm.shape == (len(LABELS), len(LABELS)) and cm.sum() == 3
    assert cm[NUE, NUE] == 1 and cm[NUE, IDLE] == 1 and cm[IDLE, IDLE] == 1


def test_scores():
    # nue: 3 frames, 2 right, 1 missed as idle; idle: 1 frame, falsely seen as yuta.
    y = torch.tensor([NUE, NUE, NUE, IDLE])
    s = scores(confusion(y, torch.tensor([NUE, NUE, IDLE, YUTA])))
    assert s["accuracy"] == 0.5
    assert s["recall"]["nue"] == 2 / 3 and s["recall"]["idle"] == 0
    assert s["precision"]["nue"] == 1 and s["precision"]["idle"] == 0 and s["precision"]["yuta"] == 0
    assert math.isnan(s["recall"]["yuta"]) and math.isnan(s["precision"]["uro"])
