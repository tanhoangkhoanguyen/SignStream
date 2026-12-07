"""Final model and the one test run: python -m signstream.train.final --name <run>.

Reads runs/<name>/config.json (from signstream.train.cv), trains on the train
split with early stopping on val (first seed), saves model.pt, then scores the
test split once, on cleaned and on raw frames, into test.json.
"""

import argparse
import json
import sys
from pathlib import Path

import torch

from signstream.data.clean import REVIEW_DIR
from signstream.data.labels import LABELS
from signstream.etl.shards import LANDMARKS_DIR
from signstream.train.cv import RUNS_DIR, read_config
from signstream.train.dataset import load_takes, read_manifest
from signstream.train.fit import fit
from signstream.train.metrics import confusion, scores
from signstream.train.model import mlp

IDLE = LABELS.index("idle")


def load_model(out: Path) -> torch.nn.Module:
    """The trained model of run dir out (model.pt), in eval mode."""
    cfg = read_config(out)
    model = mlp(cfg.hidden, cfg.dropout)
    model.load_state_dict(torch.load(out / "model.pt"))
    return model.eval()


def probabilities(model: torch.nn.Module, X: torch.Tensor) -> torch.Tensor:
    """Class probabilities per frame; frames without hands are idle, as in realtime."""
    with torch.inference_mode():
        probs = model(X).softmax(1)
        probs[~X.any(1)] = torch.nn.functional.one_hot(torch.tensor(IDLE), len(LABELS)).float()
    return probs


def predict(model: torch.nn.Module, X: torch.Tensor) -> torch.Tensor:
    """Label per frame; frames without hands are idle, as in realtime."""
    return probabilities(model, X).argmax(1)


def train_and_test(rows: list[dict], cfg, landmarks: Path = LANDMARKS_DIR,
                   review_dir: Path = REVIEW_DIR) -> tuple[torch.nn.Module, dict]:
    """Train on the train split, early stopping on val, then score the test split once, clean and raw."""
    load = lambda s, clean=True: load_takes([r for r in rows if r["split"] == s], landmarks, review_dir, clean)
    model, losses = fit(*load("train")[:2], cfg, load("val")[:2])
    result = {"seed": cfg.seed, "best_epoch": losses.index(min(losses)) + 1, "val_loss": losses}
    for name, clean in (("clean", True), ("raw", False)):
        X, y, _ = load("test", clean)
        cm = confusion(y, predict(model, X))
        result[name] = {"frames": len(y), "confusion": cm.tolist(), **scores(cm)}
    return model, result


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Train the final model and run the test once.")
    p.add_argument("--name", required=True, help="cross-validated run: runs/<name>")
    out = RUNS_DIR / p.parse_args(argv).name
    if not (out / "config.json").is_file():
        p.error(f"{out / 'config.json'} not found, run signstream.train.cv first")
    if (out / "test.json").exists():
        p.error(f"{out} is already tested")  # the test runs once

    model, result = train_and_test(read_manifest(), read_config(out))
    torch.save(model.state_dict(), out / "model.pt")
    for name in ("clean", "raw"):
        print(f"test {name}: {result[name]['frames']} frames, accuracy {result[name]['accuracy']:.4f}, "
              f"idle precision {result[name]['precision']['idle']:.4f}")
    (out / "test.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
