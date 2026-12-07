"""Tune tau of the single-time activation: python -m signstream.train.tau --name <run>.

No continuous recording: each split's raw takes are spliced into streams, each
the split's signs in random order, a stretch of a sign take between stretches
of idle takes. tau is chosen on val (highest Levenshtein accuracy, ties -> the
lower tau), then the test runs once. Writes runs/<name>/activation.json.
"""

import argparse
import json
import sys

import numpy as np
import torch

from signstream.data.labels import LABELS
from signstream.train.activation import IDLE, activate, levenshtein
from signstream.train.cv import RUNS_DIR
from signstream.train.dataset import load_takes, read_manifest
from signstream.train.final import load_model, probabilities

TAUS = (0.5, 0.6, 0.7, 0.8, 0.9)
STREAMS = 50
SIGN_FRAMES, GAP_FRAMES = (45, 90), (30, 90)  # 1.5-3 s of a sign, 1-3 s of idle
LATE = 10  # frames after a sign's stretch where its fire still counts
FPS = 30


def take_probs(model: torch.nn.Module, rows: list[dict]) -> list[tuple[int, np.ndarray]]:
    """(label index, probabilities (T, 13)) per take, on raw frames as in realtime."""
    return [(LABELS.index(r["label"]), probabilities(model, load_takes([r], clean=False)[0]).numpy())
            for r in rows]


def splice(takes: list[tuple[int, np.ndarray]], n: int, seed: int = 0) -> list[tuple]:
    """n streams: (probabilities, true signs, (start, end, label) per sign stretch)."""
    rng = np.random.default_rng(seed)
    signs = [t for t in takes if t[0] != IDLE]
    idles = [p for label, p in takes if label == IDLE]
    streams = []
    for _ in range(n):
        parts, truth, spans, t = [], [], [], 0
        for k in [*rng.permutation(len(signs)), None]:
            gap = idles[rng.integers(len(idles))]
            length = int(rng.integers(GAP_FRAMES[0], GAP_FRAMES[1] + 1))
            start = int(rng.integers(0, len(gap) - length))
            parts.append(gap[start:start + length])
            t += length
            if k is None:
                break
            label, p = signs[k]
            length = int(rng.integers(SIGN_FRAMES[0], SIGN_FRAMES[1] + 1))
            start = int(rng.integers(0, len(p) - length))
            parts.append(p[start:start + length])
            truth.append(label)
            spans.append((t, t + length, label))
            t += length
        streams.append((np.concatenate(parts), truth, spans))
    return streams


def evaluate(takes: list[tuple[int, np.ndarray]], streams: list[tuple], tau: float) -> dict:
    """Levenshtein accuracy, per-stretch outcomes and reaction on the streams;
    fires on the whole idle takes; whole sign takes that fire their sign once."""
    acc, reaction = [], []
    counts = dict(fired=0, missed=0, wrong=0, extra=0)
    for p, truth, spans in streams:
        fired = activate(p, tau)
        acc.append(1 - levenshtein([label for _, label in fired], truth) / len(truth))
        counted = set()
        for start, end, label in spans:
            mine = [x for x in fired if start <= x[0] < end + LATE]
            counted.update(mine)
            if not mine:
                counts["missed"] += 1
            elif mine[0][1] != label:
                counts["wrong"] += 1
            else:
                counts["fired"] += 1
                reaction.append((mine[0][0] - start) / FPS)
        counts["extra"] += sum(x not in counted for x in fired)
    idle = [p for label, p in takes if label == IDLE]
    return {"levenshtein": float(np.mean(acc)), **counts,
            "reaction_p50_s": float(np.median(reaction)) if reaction else None,
            "reaction_p95_s": float(np.percentile(reaction, 95)) if reaction else None,
            "idle_fires": sum(len(activate(p, tau)) for p in idle),
            "idle_minutes": sum(map(len, idle)) / FPS / 60,
            "whole_takes": sum([l for _, l in activate(p, tau)] == [label] for label, p in takes if label != IDLE),
            "sign_takes": sum(label != IDLE for label, _ in takes)}


def choose(val: dict[float, dict]) -> float:
    """The tau with the highest Levenshtein accuracy; ties -> the lowest."""
    best = max(r["levenshtein"] for r in val.values())
    return min(tau for tau, r in val.items() if r["levenshtein"] >= best - 1e-9)


def show(name: str, r: dict) -> None:
    print(f"{name}: Levenshtein {r['levenshtein']:.3f}, fired {r['fired']} missed {r['missed']} "
          f"wrong {r['wrong']} extra {r['extra']}, reaction p50 {r['reaction_p50_s']:.2f} s "
          f"p95 {r['reaction_p95_s']:.2f} s, {r['idle_fires']} idle fires in {r['idle_minutes']:.1f} min, "
          f"whole takes {r['whole_takes']}/{r['sign_takes']}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Tune tau on val, then test once.")
    p.add_argument("--name", required=True, help="final run: runs/<name>")
    out = RUNS_DIR / p.parse_args(argv).name
    if not (out / "model.pt").is_file():
        p.error(f"{out / 'model.pt'} not found, run signstream.train.final first")
    if (out / "activation.json").exists():
        p.error(f"{out} is already tested")  # the test runs once

    model, rows = load_model(out), read_manifest()
    split = lambda s: take_probs(model, [r for r in rows if r["split"] == s])
    takes = split("val")
    streams = splice(takes, STREAMS)
    val = {tau: evaluate(takes, streams, tau) for tau in TAUS}
    for tau, r in val.items():
        show(f"val tau {tau}", r)
    tau = choose(val)
    takes = split("test")
    test = evaluate(takes, splice(takes, STREAMS), tau)
    show(f"test tau {tau}", test)
    result = {"tau": tau, "window": 10, "rearm": 15, "streams": STREAMS, "val": val, "test": test}
    (out / "activation.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"wrote {out / 'activation.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
