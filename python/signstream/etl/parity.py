"""C++ vs Python extractor parity (#24): python -m signstream.etl.parity.

Extracts every manifest take with the Python reference into data/parity/ (once,
~1.5 min per take), then compares it with the C++ shards in data/landmarks/.
"""

import csv
import sys
from collections import defaultdict

import numpy as np

from signstream.data.build_manifest import MANIFEST
from signstream.etl.extract import extract_all
from signstream.etl.shards import LANDMARKS_DIR, LandmarkStore
from signstream.paths import ROOT

PARITY_DIR = ROOT / "data" / "parity"


def compare(py: np.ndarray, cpp: np.ndarray) -> dict:
    """Two (T, 2, 21, 4) extractions of one video -> agreement counts.

    slots / agree: hand slots in all frames, and those where both say the same
    present or missing. error: mean xy distance (px) over 21 landmarks for each
    hand both found in the same slot. two_hand / swapped: frames where both found
    two hands, and those where the hands sit in opposite slots (#21).
    """
    if len(py) != len(cpp):
        raise ValueError(f"frame count: Python {len(py)}, C++ {len(cpp)}")
    p, c = py[:, :, 0, 3] > 0, cpp[:, :, 0, 3] > 0
    dist = lambda a: np.linalg.norm(a[..., :2] - cpp[..., :2], axis=-1).mean(-1)  # (T, 2)
    err, cross = dist(py), dist(py[:, ::-1])
    two = (p & c).all(1)
    return {"slots": p.size, "agree": int((p == c).sum()), "error": err[p & c],
            "two_hand": int(two.sum()), "swapped": int((cross.sum(1) < err.sum(1))[two].sum())}


def summarize(results: list[dict]) -> dict:
    """compare() results of several takes -> totals and error stats (px)."""
    total = lambda k: sum(r[k] for r in results)
    err = np.concatenate([r["error"] for r in results])
    return {"takes": len(results), "agree": total("agree") / total("slots"),
            "mean": float(err.mean()), "p95": float(np.percentile(err, 95)),
            "two_hand": total("two_hand"), "swapped": total("swapped")}


def main() -> int:
    if not (PARITY_DIR / "index.csv").is_file():
        extract_all(MANIFEST, ROOT, PARITY_DIR)
    with MANIFEST.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    py, cpp = LandmarkStore(PARITY_DIR), LandmarkStore(LANDMARKS_DIR)
    by_label, failed = defaultdict(list), 0
    for r in rows:
        try:
            by_label[r["label"]].append(compare(py.load_take(r["take_id"]), cpp.load_take(r["take_id"])))
        except ValueError as e:  # frame counts differ (#54)
            print(f"{r['take_id']}: {e}")
            failed += 1
    print(f"{'label':28s} takes presence  mean px  p95 px  swapped / two-hand frames")
    for label, results in [*sorted(by_label.items()), ("all", sum(by_label.values(), []))]:
        s = summarize(results)
        print(f"{label:28s} {s['takes']:5d} {100 * s['agree']:7.2f}% {s['mean']:8.2f} {s['p95']:7.2f}"
              f"  {s['swapped']} / {s['two_hand']}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
