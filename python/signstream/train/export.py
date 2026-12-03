"""Export a trained run for C++: python -m signstream.train.export --name <run>.

runs/<name>/model.pt -> models/classifier.onnx, one file. Input "features"
(batch, 170) float32, output "logits" (batch, 13). Metadata "labels" = LABELS
joined by commas, so C++ takes the label order from the model itself.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from signstream.data.labels import LABELS
from signstream.etl.features import N_FEATURES
from signstream.hands.get_models import MODELS_DIR
from signstream.train.cv import RUNS_DIR, read_config
from signstream.train.dataset import load_takes, read_manifest
from signstream.train.model import mlp

CLASSIFIER = MODELS_DIR / "classifier.onnx"
TOLERANCE = 1e-4  # max abs logit diff, ONNX Runtime vs PyTorch


def export(model: torch.nn.Module, path: Path) -> None:
    program = torch.onnx.export(model.eval(), (torch.zeros(2, N_FEATURES),), dynamo=True,
                                verbose=False, input_names=["features"], output_names=["logits"],
                                dynamic_shapes=({0: torch.export.Dim("batch")},))
    program.model.metadata_props["labels"] = ",".join(LABELS)
    program.save(path, external_data=False)


def max_diff(model: torch.nn.Module, path: Path, X: torch.Tensor) -> float:
    """Max abs logit difference, ONNX Runtime vs PyTorch, on X (N, 170)."""
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    with torch.inference_mode():
        ref = model.eval()(X).numpy()
    return float(np.abs(session.run(None, {"features": X.numpy()})[0] - ref).max())


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Export a trained run to models/classifier.onnx.")
    p.add_argument("--name", required=True, help="trained run: runs/<name>")
    out = RUNS_DIR / p.parse_args(argv).name
    if not (out / "model.pt").is_file():
        p.error(f"{out / 'model.pt'} not found, run signstream.train.final first")

    cfg = read_config(out)
    model = mlp(cfg.hidden, cfg.dropout)
    model.load_state_dict(torch.load(out / "model.pt"))
    export(model, CLASSIFIER)
    X, _, _ = load_takes([r for r in read_manifest() if r["split"] == "test"])
    diff = max_diff(model, CLASSIFIER, X[torch.linspace(0, len(X) - 1, 100).long()])  # across takes
    print(f"wrote {CLASSIFIER}; max abs diff vs PyTorch on 100 test frames: {diff:.1e}")
    if diff >= TOLERANCE:
        print(f"error: diff above {TOLERANCE}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
