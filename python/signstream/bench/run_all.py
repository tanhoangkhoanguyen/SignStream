"""Reproduce the headline benchmarks (#38): python -m signstream.bench.run_all.

Output under data/bench/<time>/ (local). First, on a cool machine, realtime
latency: the first test take of each label replayed through realtime --log at
30 fps, in rounds, median over rounds (#36, latency.json). Then on every
manifest take: ETL speed of the C++ extractor (6 workers x 2 ORT threads, #28)
vs the Python flow (MediaPipe, one process), runs alternated, median wall time
each (#31); the landmark parity of the two (#24) and the test accuracy of the
model config trained on each flow's landmarks (#31, accuracy.json); last,
where the time goes, on the first take of each label: C++ --profile vs the
steps of the Python flow (#44). Rows go to bench/results.csv. Hours on the
full data: run it on AC power with other apps closed.
"""

import argparse
import csv
import json
import re
import statistics
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np

from signstream.bench.latency import percentiles, stage_spans
from signstream.data.build_manifest import MANIFEST
from signstream.etl.extract import extract_all
from signstream.etl.parity import compare, summarize
from signstream.etl.shards import LandmarkStore
from signstream.paths import ROOT
from signstream.train.cv import RUNS_DIR, read_config
from signstream.train.dataset import read_manifest
from signstream.train.final import train_and_test

BENCH_DIR = ROOT / "data" / "bench"
RESULTS = ROOT / "bench" / "results.csv"
EXE = ".exe" if sys.platform == "win32" else ""
EXTRACT, REALTIME = (ROOT / "build" / "Release" / f"{app}{EXE}" for app in ("extract", "realtime"))
CPP, PYTHON = "C++ + ONNX: 6 workers x 2 ORT threads", "Python: MediaPipe VIDEO mode one process"


def timed(run) -> tuple:
    """(run's value, its wall time in s)."""
    start = time.perf_counter()
    value = run()
    return value, time.perf_counter() - start


def read_index(landmarks: Path) -> list[dict]:
    with (landmarks / "index.csv").open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def first_per_label(rows: list[dict]) -> list[dict]:
    """Each label's first row, in row order."""
    first = {}
    for r in rows:
        first.setdefault(r["label"], r)
    return list(first.values())


def write_manifest(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def parse_realtime(stdout: str) -> tuple[Path, int, int]:
    """realtime --log's output -> (latency log, frames shown, frames dropped)."""
    frames = re.search(r"^frames shown: (\d+), dropped: (\d+)$", stdout, re.M)
    return Path(re.search(r"^latency: (.+)$", stdout, re.M)[1]), int(frames[1]), int(frames[2])


def replay(takes: list[dict]) -> dict:
    """One round of realtime --log over the takes: frames shown, dropped, p50/p99 ms per stage of all frames."""
    spans, shown, dropped = [], 0, 0
    for r in takes:
        run = subprocess.run([str(REALTIME), "--log", str(ROOT / r["path"])], check=True, capture_output=True,
                             text=True)
        log, s, d = parse_realtime(run.stdout)
        names, take_spans = stage_spans(log)
        spans.append(take_spans)
        shown, dropped = shown + s, dropped + d
    return {"shown": shown, "dropped": dropped, "p50_p99_ms": percentiles(names, np.concatenate(spans))}


def median_round(rounds: list[dict]) -> dict:
    """Median over the rounds of each number: frames shown, dropped, each stage's p50 and p99."""
    med = lambda values: float(np.median(values))
    return {"shown": med([r["shown"] for r in rounds]), "dropped": med([r["dropped"] for r in rounds]),
            "p50_p99_ms": {n: tuple(med([r["p50_p99_ms"][n][i] for r in rounds]) for i in (0, 1))
                           for n in rounds[0]["p50_p99_ms"]}}


def latency_line(r: dict) -> str:
    return f"{r['shown']:.0f} frames shown, {r['dropped']:.0f} dropped; p50 / p99 ms " + ", ".join(
        f"{n} {a:.1f} / {b:.1f}" for n, (a, b) in r["p50_p99_ms"].items())


def parse_profile(stdout: str) -> dict[str, float]:
    """extract --profile's table (after the "stage" header line) -> ms/frame per stage."""
    lines = stdout.splitlines()
    start = next(i for i, line in enumerate(lines) if line.split()[:1] == ["stage"]) + 1
    return {stage: float(ms) for stage, _, _, ms in (line.split() for line in lines[start:] if line.strip())}


def stage_row(flow: str, ms: dict[str, float], wall: float, takes: int, frames: int, day: str) -> dict:
    """bench/results.csv row of one flow's stage times (ms/frame)."""
    total = sum(ms.values())
    return {"issue": 44, "date": day, "config": flow, "takes": takes, "frames": frames, "runs": 1,
            "wall_s": f"{wall:.2f}",
            **{f"{s}_ms_per_frame": f"{ms[s]:.2f}" for s in ("decode", "palm", "landmark") if s in ms},
            "setup": "run_all; first take of each label; "
                     + ", ".join(f"{s} {v:.2f} ms/frame {100 * v / total:.1f}%" for s, v in ms.items())}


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
    p.add_argument("--model", default="mlp_v2", help="run whose config is trained on each flow (#31)")
    p.add_argument("--latency-rounds", type=int, default=3)
    args = p.parse_args(argv)
    cfg = read_config(RUNS_DIR / args.model)
    for app in (EXTRACT, REALTIME):
        if not app.is_file():
            p.error(f"{app} not found, build Release first (README)")
    out = BENCH_DIR / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    manifest = read_manifest(MANIFEST)  # MANIFEST takes as rows

    replayed, rounds = first_per_label([r for r in manifest if r["split"] == "test"]), []
    for i in range(args.latency_rounds):  # realtime latency (#36), before the hours of load heat the laptop
        rounds.append(replay(replayed))
        print(f"realtime round {i + 1}: {latency_line(rounds[-1])}", flush=True)
    latency = {"takes": [r["take_id"] for r in replayed], "rounds": rounds, "median": median_round(rounds)}
    (out / "latency.json").write_text(json.dumps(latency, indent=1), encoding="utf-8")
    print(f"realtime on {len(replayed)} test takes, median of {len(rounds)} rounds: {latency_line(latency['median'])}")

    walls = {CPP: [], PYTHON: []}
    for i in range(max(args.cpp_runs, args.python_runs)):  # alternated, as in #31
        if i < args.cpp_runs:
            cmd = [str(EXTRACT), "--manifest", str(MANIFEST), "--out", str(out / f"cpp_{i}")]
            walls[CPP].append(timed(lambda: subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL))[1])
            print(f"C++ run {i + 1}: {walls[CPP][-1]:.0f} s", flush=True)
        if i < args.python_runs:
            walls[PYTHON].append(timed(lambda: extract_all(MANIFEST, ROOT, out / f"python_{i}"))[1])
            print(f"Python run {i + 1}: {walls[PYTHON][-1]:.0f} s", flush=True)

    day = date.today().isoformat()
    index = read_index(out / "cpp_0")
    rows = speed_rows(walls, len(index), sum(int(r["length"]) for r in index), day)
    for r in rows:
        print(f"{r['config']}: median {r['wall_s']} s ({r['setup']})")
    if walls[PYTHON]:
        speedup = statistics.median(walls[PYTHON]) / statistics.median(walls[CPP])
        py, cpp = LandmarkStore(out / "python_0"), LandmarkStore(out / "cpp_0")
        s = summarize([compare(py.load_take(r["take_id"]), cpp.load_take(r["take_id"])) for r in index])
        print(f"speedup {speedup:.1f}x; parity: presence {100 * s['agree']:.2f}%, mean {s['mean']:.2f} px, "
              f"p95 {s['p95']:.2f} px, swapped {s['swapped']} / {s['two_hand']} two-hand frames")

    accuracy = {flow: train_and_test(manifest, cfg, out / f"{name}_0")[1]  # the model config on each flow (#31)
                for flow, name, w in ((CPP, "cpp", walls[CPP]), (PYTHON, "python", walls[PYTHON])) if w}
    (out / "accuracy.json").write_text(json.dumps(accuracy, indent=1), encoding="utf-8")
    for flow, a in accuracy.items():
        print(f"{args.model} config on {flow} landmarks: " + ", ".join(
            f"test {k} {100 * a[k]['accuracy']:.2f}% ({a[k]['frames']} frames, idle precision "
            f"{a[k]['precision']['idle']:.3f})" for k in ("raw", "clean")))

    sample = out / "sample.csv"  # where the time goes (#44)
    write_manifest(sample, first_per_label(manifest))
    cmd = [str(EXTRACT), "--manifest", str(sample), "--out", str(out / "stages_cpp"), "--profile"]
    run, cpp_wall = timed(lambda: subprocess.run(cmd, check=True, capture_output=True, text=True))
    sampled = read_index(out / "stages_cpp")
    takes, frames = len(sampled), sum(int(r["length"]) for r in sampled)
    times = {}
    py_wall = timed(lambda: extract_all(sample, ROOT, out / "stages_python", times))[1]
    stages = [stage_row(CPP + " (stage times summed over workers)", parse_profile(run.stdout), cpp_wall,
                        takes, frames, day),
              stage_row(PYTHON, {s: 1000 * v / frames for s, v in times.items()}, py_wall, takes, frames, day)]
    for r in stages:
        print(f"{r['config']}: {r['wall_s']} s; {r['setup']}")
    append_rows(RESULTS, rows + stages)
    print(f"wrote {RESULTS} and {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
