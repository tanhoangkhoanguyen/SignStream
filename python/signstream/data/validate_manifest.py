"""Check every take in data/manifest.csv decodes and matches the recording format.

    uv run python -m signstream.data.validate_manifest
"""

import csv
import os
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2

from signstream.data.labels import LABELS
from signstream.data.record import FPS, HEIGHT, WIDTH
from signstream.paths import ROOT

MANIFEST = ROOT / "data" / "manifest.csv"
REPORT = ROOT / "data" / "manifest_report.txt"
CODEC = "HFYU"  # record.py's lossless codec
SPLITS = ("train", "val", "test")


def probe(path: Path) -> str | None:
    """Decode every frame. Return what is wrong with the take, or None if fine."""
    if not path.is_file():
        return "missing"
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    try:
        if not cap.isOpened():
            return "cannot open"
        size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        fps = cap.get(cv2.CAP_PROP_FPS)
        codec = int(cap.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little").decode(errors="replace")
        declared = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))  # from the header
        frames = 0
        while cap.grab():  # decodes but skips the BGR conversion that read() does
            frames += 1
    finally:
        cap.release()
    if frames == 0:
        return "no decodable frames"
    problems = []
    if frames != declared:  # a cut file still opens but decodes fewer frames
        problems.append(f"{frames} of {declared} frames decode")
    if codec != CODEC:
        problems.append(f"codec {codec}, expected {CODEC}")
    if size != (WIDTH, HEIGHT):
        problems.append(f"{size[0]}x{size[1]}, expected {WIDTH}x{HEIGHT}")
    if abs(fps - FPS) > 0.5:
        problems.append(f"{fps:.2f} fps, expected {FPS}")
    return "; ".join(problems) or None


def check_all(rows: list[dict], root: Path, workers: int | None = None) -> dict[str, str]:
    """Probe takes in parallel (OpenCV releases the GIL while decoding).

    Returns {path: problem} for bad takes only.
    """
    with ThreadPoolExecutor(workers or os.cpu_count()) as pool:
        problems = pool.map(lambda r: probe(root / r["path"]), rows)
        return {r["path"]: p for r, p in zip(rows, problems) if p}


def report(rows: list[dict], bad: dict[str, str]) -> str:
    """Take counts per label and split, empty splits, and bad takes. No
    timestamps, so the committed report only changes when the data does."""
    counts = Counter((r["label"], r["split"]) for r in rows)
    w = max(map(len, LABELS))
    lines = [f"takes: {len(rows)}  bad: {len(bad)}", "",
             f"{'label':<{w}}" + "".join(f"{s:>7}" for s in (*SPLITS, "total"))]
    empty = []
    for label in LABELS:
        n = [counts[label, s] for s in SPLITS]
        lines.append(f"{label:<{w}}" + "".join(f"{x:>7}" for x in (*n, sum(n))))
        empty += [f"{label} ({s})" for s, x in zip(SPLITS, n) if x == 0]
    if empty:
        lines += ["", "Empty split: " + ", ".join(empty)]
    if bad:
        lines += ["", "Bad takes:", *(f"  {p}: {e}" for p, e in bad.items())]
    return "\n".join(lines) + "\n"


def main() -> int:
    if not MANIFEST.is_file():
        print(f"error: {MANIFEST} not found, run build_manifest.py first", file=sys.stderr)
        return 1
    with MANIFEST.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    bad = check_all(rows, ROOT)
    text = report(rows, bad)
    REPORT.write_text(text, encoding="utf-8", newline="\n")  # written even if bad, to debug
    print(text, end="")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
