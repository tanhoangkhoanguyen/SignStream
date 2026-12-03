"""Cross-validation by take: python -m signstream.train.cv --name <run>.

One model per (fold, seed) on the non-test takes; the test split is never loaded.
Saves config.json and cv.json (per-run metrics, mean ± std) to runs/<name>/.
"""

import argparse
import json
import statistics
import sys
from dataclasses import asdict, fields, replace
from pathlib import Path

import torch

from signstream.data.labels import LABELS
from signstream.paths import ROOT
from signstream.train.dataset import cv_folds, load_takes, read_manifest
from signstream.train.fit import Config, fit
from signstream.train.metrics import confusion, scores

RUNS_DIR = ROOT / "runs"
K = 4


def cross_validate(X, y, fold, cfg: Config, seeds: list[int]) -> list[dict]:
    """Train on every fold but k, validate on fold k, for each k and seed."""
    runs = []
    for k in range(K):
        val = fold == k
        for seed in seeds:
            model, losses = fit(X[~val], y[~val], replace(cfg, seed=seed), (X[val], y[val]))
            with torch.inference_mode():
                cm = confusion(y[val], model(X[val]).argmax(1))
            runs.append({"fold": k, "seed": seed, "best_epoch": losses.index(min(losses)) + 1,
                         "val_loss": losses, "confusion": cm.tolist(), **scores(cm)})
            print(f"fold {k} seed {seed}: best epoch {runs[-1]['best_epoch']}, "
                  f"accuracy {runs[-1]['accuracy']:.4f}", flush=True)
    return runs


def summarize(runs: list[dict]) -> dict:
    """Mean and std over runs."""
    stat = lambda v: {"mean": statistics.mean(v), "std": statistics.stdev(v)}
    return {"accuracy": stat([r["accuracy"] for r in runs]),
            "recall": {l: stat([r["recall"][l] for r in runs]) for l in LABELS},
            "idle_precision": stat([r["precision"]["idle"] for r in runs])}


def read_config(out: Path) -> Config:
    """Config that main() saved to out, with the first seed."""
    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    seeds, _ = config.pop("seeds"), config.pop("folds")
    return Config(**config | {"hidden": tuple(config["hidden"]), "seed": seeds[0]})


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="4-fold cross-validation by take.")
    p.add_argument("--name", required=True, help="output folder: runs/<name>")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--hidden", type=int, nargs="*", default=list(Config.hidden))
    for f in fields(Config):
        if f.name not in ("hidden", "seed"):
            p.add_argument(f"--{f.name}", type=type(f.default), default=f.default)
    args = vars(p.parse_args(argv))
    name, seeds = args.pop("name"), args.pop("seeds")
    cfg = Config(**args | {"hidden": tuple(args["hidden"])})
    out = RUNS_DIR / name
    if out.exists():
        p.error(f"{out} exists, pick another --name")  # never overwrite results

    rows = [r for r in read_manifest() if r["split"] != "test"]
    X, y, take = load_takes(rows)
    runs = cross_validate(X, y, cv_folds(rows, K)[take], cfg, seeds)
    summary = summarize(runs)
    out.mkdir(parents=True)
    config = {k: v for k, v in asdict(cfg).items() if k != "seed"} | {"seeds": seeds, "folds": K}
    (out / "config.json").write_text(json.dumps(config, indent=1), encoding="utf-8")
    (out / "cv.json").write_text(json.dumps({"summary": summary, "runs": runs}, indent=1),
                                 encoding="utf-8")
    acc = summary["accuracy"]
    print(f"accuracy {acc['mean']:.4f} +/- {acc['std']:.4f}; worst recall: " + ", ".join(
        f"{l} {s['mean']:.3f}" for l, s in sorted(summary["recall"].items(),
                                                  key=lambda i: i[1]["mean"])[:3]))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
