"""p50/p99 per stage of a realtime latency log (#36).

    uv run python -m signstream.bench.latency data/latency/<time>.csv

The log has one row per frame and one column per timestamp, in pipeline order
(apps/realtime.cpp). A stage is the time from one timestamp to the next, named
after the later one; end_to_end runs from the first to the last.
"""

import csv
import sys
from pathlib import Path

import numpy as np

WARMUP_FRAMES = 30  # ~1 s at 30 fps: ONNX Runtime's first runs are slow


def stage_spans(log: Path) -> tuple[list[str], np.ndarray]:
    """Stage names and their spans in ms, (frames after the warm-up, stages)."""
    with log.open(newline="", encoding="utf-8") as f:
        header = next(csv.reader(f))
    stamps = np.loadtxt(log, delimiter=",", skiprows=1, ndmin=2)[WARMUP_FRAMES:, 1:]
    if len(stamps) == 0:
        raise ValueError(f"{log}: no frames after the {WARMUP_FRAMES}-frame warm-up")
    names = [
        h.removesuffix("_ms") 
        for h in header[2:]
    ] + ["end_to_end"]
    spans = np.column_stack([
        np.diff(stamps, axis=1), 
        stamps[:, -1] - stamps[:, 0]
    ])
    return names, spans


def percentiles(names: list[str], spans: np.ndarray) -> dict[str, tuple[float, float]]:
    """Stage name -> (p50, p99) in ms."""
    p50, p99 = np.percentile(spans, [50, 99], axis=0)
    return {n: (float(a), float(b)) for n, a, b in zip(names, p50, p99)}


def stage_percentiles(log: Path) -> dict[str, tuple[float, float]]:
    """Stage name -> (p50, p99) in ms, over the frames after the warm-up."""
    return percentiles(*stage_spans(log))


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: python -m signstream.bench.latency <latency.csv>", file=sys.stderr)
        return 2
    try:
        stats = stage_percentiles(Path(sys.argv[1]))
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"{'stage':<12} {'p50 ms':>8} {'p99 ms':>8}")
    for name, (p50, p99) in stats.items():
        print(f"{name:<12} {p50:8.1f} {p99:8.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
