"""Final model and the one test run: python -m signstream.train.final --name <run>.

Reads runs/<name>/config.json (from signstream.train.cv), trains on the train
split with early stopping on val (first seed), saves model.pt, then scores the
test split once, on cleaned and on raw frames, into test.json.
"""

import argparse
import json
import sys

import torch

from signstream.data.labels import LABELS
from signstream.train.cv import RUNS_DIR
from signstream.train.dataset import load_takes, read_manifest
from signstream.train.fit import Config, fit
from signstream.train.metrics import confusion, scores

IDLE = LABELS.index("idle")


def predict(model: torch.nn.Module, X: torch.Tensor) -> torch.Tensor:
    """Label per frame; frames without hands are idle, as in realtime."""
    with torch.inference_mode():
        pred = model(X).argmax(1)
        pred[~X.any(1)] = IDLE
    return pred


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Train the final model and run the test once.")
    p.add_argument("--name", required=True, help="cross-validated run: runs/<name>")
    out = RUNS_DIR / p.parse_args(argv).name
    if not (out / "config.json").is_file():
        p.error(f"{out / 'config.json'} not found, run signstream.train.cv first")
    if (out / "test.json").exists():
        p.error(f"{out} is already tested")  # the test runs once

    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    seeds, _ = config.pop("seeds"), config.pop("folds")
    cfg = Config(**config | {"hidden": tuple(config["hidden"]), "seed": seeds[0]})
    rows = read_manifest()
    split = lambda s: [r for r in rows if r["split"] == s]
    model, losses = fit(*load_takes(split("train"))[:2], cfg, load_takes(split("val"))[:2])
    torch.save(model.state_dict(), out / "model.pt")

    result = {"seed": cfg.seed, "best_epoch": losses.index(min(losses)) + 1, "val_loss": losses}
    for name, clean in (("clean", True), ("raw", False)):
        X, y, _ = load_takes(split("test"), clean=clean)
        cm = confusion(y, predict(model, X))
        result[name] = {"confusion": cm.tolist(), **scores(cm)}
        print(f"test {name}: {len(y)} frames, accuracy {result[name]['accuracy']:.4f}, "
              f"idle precision {result[name]['precision']['idle']:.4f}")
    (out / "test.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
