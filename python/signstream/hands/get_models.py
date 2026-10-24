"""Download MediaPipe's hand landmarker and its test photos into models/ (not versioned).

    uv run python -m signstream.hands.get_models

The .task file is a zip of the palm detector and the landmark model; the C++
extractor converts the same two models to ONNX.
"""

import hashlib
import os
import sys
import urllib.request
from pathlib import Path

from signstream.paths import ROOT

MODELS_DIR = ROOT / "models"
HAND_LANDMARKER = MODELS_DIR / "hand_landmarker.task"
URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
       "hand_landmarker/float16/1/hand_landmarker.task")
SHA256 = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"
# MediaPipe's own photos of real hands, for the conversion check and the
# comparison with MediaPipe (tests/test_hands_parity.py).
TEST_IMAGES = {
    "right_hands.jpg": "4b5134daa4cb60465535239535f9f74c2842aba3aa5fd30bf04ef5678f93d87f",
    "left_hands.jpg": "240c082e80128ff1ca8a83ce645e2ba4d8bc30f0967b7991cf5fa375bab489e1",
}
IMAGE_URL = "https://storage.googleapis.com/mediapipe-assets/"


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
    for name, expected in TEST_IMAGES.items():
        fetch(IMAGE_URL + name, MODELS_DIR / name, expected)
    return 0


if __name__ == "__main__":
    sys.exit(main())
