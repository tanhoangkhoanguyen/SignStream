"""Tests for the ONNX export."""

import onnxruntime as ort
import torch

from signstream.data.labels import LABELS
from signstream.etl.features import N_FEATURES
from signstream.train.export import TOLERANCE, export, max_diff
from signstream.train.model import mlp


def test_export_matches_pytorch_with_any_batch_and_carries_labels_and_tau(tmp_path):
    model = mlp((8,), dropout=0.5)
    with torch.no_grad():  # non-trivial BatchNorm stats
        model[1].running_mean.uniform_(-1, 1)
        model[1].running_var.uniform_(0.5, 2)
    path = tmp_path / "classifier.onnx"
    export(model, path, 0.85)
    assert [f.name for f in tmp_path.iterdir()] == [path.name]  # weights inside, one file
    meta = ort.InferenceSession(str(path)).get_modelmeta().custom_metadata_map
    assert meta["labels"].split(",") == list(LABELS)
    assert float(meta["tau"]) == 0.85
    for batch in (1, 5):
        assert max_diff(model, path, torch.randn(batch, N_FEATURES)) < TOLERANCE
