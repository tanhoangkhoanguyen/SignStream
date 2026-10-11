"""Record labeled webcam takes (see data/PROTOCOL.md).

Takes are saved as data/raw/self/<label>/<session>_<idx>.mkv.
"""

import re
from pathlib import Path

from labels import LABELS

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "self"

_SESSION_RE = re.compile(r"s\d+")
_TAKE_RE = re.compile(r"s\d+_(\d{3,})\.mkv")


def check_args(label: str, session: str) -> None:
    if label not in LABELS:
        raise ValueError(f"unknown label {label!r}, expected one of {LABELS}")
    if not _SESSION_RE.fullmatch(session):
        raise ValueError(f"session must look like s1, s2, ... (got {session!r})")


def take_path(label_dir: Path, session: str, idx: int) -> Path:
    return label_dir / f"{session}_{idx:03d}.mkv"


def next_index(label_dir: Path, session: str) -> int:
    """Highest existing index + 1, so a new take never overwrites an old one."""
    used = [
        int(m[1])
        for p in label_dir.glob(f"{session}_*.mkv")
        if (m := _TAKE_RE.fullmatch(p.name))
    ]
    return max(used, default=0) + 1
