"""Build data/manifest.csv: one row per take under data/raw (see data/PROTOCOL.md)."""

import csv
import hashlib
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

from signstream.data.labels import LABELS
from signstream.paths import ROOT

RAW_DIR = ROOT / "data" / "raw"
MANIFEST = ROOT / "data" / "manifest.csv"
COLUMNS = ("take_id", "path", "label", "source", "group", "split")
TEST_FRAC = VAL_FRAC = 0.2

_TAKE_RE = re.compile(r"(s\d+)_(\d{3,})\.mkv")
_LABEL_ORDER = {label: i for i, label in enumerate(LABELS)}
_OS_JUNK = frozenset({"Thumbs.db", "desktop.ini", ".DS_Store"})  # created by file browsers


def scan(raw_dir: Path) -> tuple[list[dict], list[str]]:
    """Return (takes, unexpected files), in one walk over raw_dir.

    Anything that is not data/raw/self/<label>/<session>_<idx>.mkv is unexpected,
    including *.part.mkv left by a crashed recording.
    """
    takes, unexpected = [], []
    for dirpath, _, files in os.walk(raw_dir):
        rel_dir = Path(dirpath).relative_to(raw_dir)
        parts = rel_dir.parts
        # Per directory, not per file: is this data/raw/self/<known label>?
        label = parts[1] if len(parts) == 2 and parts[0] == "self" else None
        if label not in _LABEL_ORDER:
            label = None
        for name in files:
            if name in _OS_JUNK:
                continue
            rel = (rel_dir / name).as_posix()
            m = _TAKE_RE.fullmatch(name) if label else None
            if not m:
                unexpected.append(rel)
                continue
            session = m[1]
            takes.append({
                "take_id": rel.removesuffix(".mkv"),
                "path": f"data/raw/{rel}",
                "label": label,
                "source": "self",
                "group": session,
                # Natural order: label as in LABELS, s2 before s10, idx numeric.
                "_key": (_LABEL_ORDER[label], int(session[1:]), int(m[2])),
            })
    takes.sort(key=lambda c: c.pop("_key"))  # key() runs once per item
    unexpected.sort()
    return takes, unexpected


def _hash(take_id: str) -> bytes:
    return hashlib.blake2b(take_id.encode(), digest_size=8).digest()


def assign_splits(takes: list[dict], test: float = TEST_FRAC, val: float = VAL_FRAC) -> None:
    """Per label: 20% test, 20% val, rest train. Sets take["split"] in place.

    Takes are ranked by a hash of take_id, so the split is random-like but
    reproducible without a seed and independent of input order.
    """
    by_label = defaultdict(list)
    for c in takes:
        by_label[c["label"]].append(c)
    for group in by_label.values():
        group.sort(key=lambda c: _hash(c["take_id"]))
        n_test = int(len(group) * test + 0.5)  # round half up (round() is banker's)
        n_val = int(len(group) * val + 0.5)
        for i, c in enumerate(group):
            c["split"] = "test" if i < n_test else "val" if i < n_test + n_val else "train"


def write_manifest(takes: list[dict], path: Path) -> None:
    """Write via a temp file so a crash never leaves a half-written manifest."""
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, COLUMNS)
        w.writeheader()
        w.writerows(takes)
    os.replace(tmp, path)


def main() -> int:
    takes, unexpected = scan(RAW_DIR)
    if unexpected:
        print(f"error: {len(unexpected)} unexpected files under {RAW_DIR}:",
              *unexpected, sep="\n  ", file=sys.stderr)
        return 1
    if not takes:
        print(f"error: no takes under {RAW_DIR}", file=sys.stderr)
        return 1
    assign_splits(takes)
    write_manifest(takes, MANIFEST)
    print(f"wrote {len(takes)} takes to {MANIFEST}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
