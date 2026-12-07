"""Reproduce the headline benchmarks (#38): python -m signstream.bench.run_all.

On every manifest take, output under data/bench/<time>/ (local): ETL speed of
the C++ extractor (6 workers x 2 ORT threads, #28) vs the Python flow
(MediaPipe, one process), runs alternated, median wall time each (#31); then
the landmark parity of the two (#24). Rows go to bench/results.csv. Hours on
the full data: run it on AC power with other apps closed.
"""

import argparse
import csv
import statistics
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

from signstream.data.build_manifest import MANIFEST
from signstream.etl.extract import extract_all
from signstream.etl.parity import compare, summarize
from signstream.etl.shards import LandmarkStore
from signstream.paths import ROOT

BENCH_DIR = ROOT / "data" / "bench"
RESULTS = ROOT / "bench" / "results.csv"
EXTRACT = ROOT / "build" / "Release" / ("extract.exe" if sys.platform == "win32" else "extract")
CPP, PYTHON = "C++ + ONNX: 6 workers x 2 ORT threads", "Python: MediaPipe VIDEO mode one process"


def timed(run) -> float:
    start = time.perf_counter()
    run()
    return time.perf_counter() - start


def speed_rows(walls: dict[str, list[float]], takes: int, frames: int, day: str) -> list[dict]:
    """bench/results.csv rows: median wall time per flow, every run in setup."""
    return [{"issue": 38, "date": day, "config": flow, "takes": takes, "frames": frames, "runs": len(w),
             "wall_s": f"{statistics.median(w):.2f}",
             "setup": "run_all; runs " + " / ".join(f"{x:.0f}" for x in w) + " s"}
            for flow, w in walls.items() if w]


def append_rows(path: Path, rows: list[dict]) -> None:
    """Append rows under the file's own header; columns a row lacks stay empty."""
    with path.open(newline="", encoding="utf-8") as f:
        header = next(csv.reader(f))
    with path.open("a", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, header, restval="").writerows(rows)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Reproduce the headline benchmarks.")
    p.add_argument("--cpp-runs", type=int, default=3)
    p.add_argument("--python-runs", type=int, default=1)
    args = p.parse_args(argv)
    if not EXTRACT.is_file():
        p.error(f"{EXTRACT} not found, build Release first (README)")
    out = BENCH_DIR / time.strftime("%Y%m%d-%H%M%S")

    walls = {CPP: [], PYTHON: []}
    for i in range(max(args.cpp_runs, args.python_runs)):  # alternated, as in #31
        if i < args.cpp_runs:
            cmd = [str(EXTRACT), "--manifest", str(MANIFEST), "--out", str(out / f"cpp_{i}")]
            walls[CPP].append(timed(lambda: subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)))
            print(f"C++ run {i + 1}: {walls[CPP][-1]:.0f} s", flush=True)
        if i < args.python_runs:
            walls[PYTHON].append(timed(lambda: extract_all(MANIFEST, ROOT, out / f"python_{i}")))
            print(f"Python run {i + 1}: {walls[PYTHON][-1]:.0f} s", flush=True)

    with (out / "cpp_0" / "index.csv").open(newline="", encoding="utf-8") as f:
        index = list(csv.DictReader(f))
    rows = speed_rows(walls, len(index), sum(int(r["length"]) for r in index), date.today().isoformat())
    append_rows(RESULTS, rows)
    for r in rows:
        print(f"{r['config']}: median {r['wall_s']} s ({r['setup']})")
    if walls[PYTHON]:
        speedup = statistics.median(walls[PYTHON]) / statistics.median(walls[CPP])
        py, cpp = LandmarkStore(out / "python_0"), LandmarkStore(out / "cpp_0")
        s = summarize([compare(py.load_take(r["take_id"]), cpp.load_take(r["take_id"])) for r in index])
        print(f"speedup {speedup:.1f}x; parity: presence {100 * s['agree']:.2f}%, mean {s['mean']:.2f} px, "
              f"p95 {s['p95']:.2f} px, swapped {s['swapped']} / {s['two_hand']} two-hand frames")
    print(f"wrote {RESULTS} and {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
