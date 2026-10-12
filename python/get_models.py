"""Download MediaPipe's hand landmarker into models/ (not versioned).

    uv run python python/get_models.py

The .task file is a zip of the palm detector and the landmark model; the C++
extractor converts the same two models to ONNX.
"""

import hashlib
import os
import sys
import urllib.request
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
HAND_LANDMARKER = MODELS_DIR / "hand_landmarker.task"
URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
       "hand_landmarker/float16/1/hand_landmarker.task")
SHA256 = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(url: str, path: Path, expected: str) -> bool:
    """Download url to path unless it is already there. Returns True if downloaded.

    The hash is checked before the file is moved into place, so a bad or cut
    download never replaces a good model.
    """
    if path.is_file() and sha256(path) == expected:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        urllib.request.urlretrieve(url, tmp)
        if (got := sha256(tmp)) != expected:
            raise ValueError(f"{url}: sha256 {got}, expected {expected}")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return True


def main() -> int:
    downloaded = fetch(URL, HAND_LANDMARKER, SHA256)
    print(f"{'downloaded' if downloaded else 'up to date'}: {HAND_LANDMARKER}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
