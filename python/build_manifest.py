"""Build data/manifest.csv: one row per take under data/raw (see data/PROTOCOL.md)."""

import os
import re
from pathlib import Path

from labels import LABELS

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"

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
