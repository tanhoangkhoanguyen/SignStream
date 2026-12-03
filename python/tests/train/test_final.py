"""Tests for the final model's predictions."""

import torch

from signstream.data.labels import LABELS
from signstream.etl.features import N_FEATURES
from signstream.train.final import predict
from signstream.train.model import mlp


def test_frames_without_hands_are_idle_others_go_to_the_model():
    model = mlp((), 0).eval()
    with torch.no_grad():
        model[0].weight.zero_()
        model[0].bias.copy_(torch.arange(len(LABELS)) == LABELS.index("nue"))  # always nue
    X = torch.zeros(3, N_FEATURES)
    X[1, 3] = 1  # one hand present
    assert predict(model, X).tolist() == [LABELS.index("idle"), LABELS.index("nue"), LABELS.index("idle")]
