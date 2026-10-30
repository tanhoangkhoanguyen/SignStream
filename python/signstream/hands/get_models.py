"""Download MediaPipe's models and test photos into models/ (not versioned).

    uv run python -m signstream.hands.get_models

The hand landmarker .task is a zip of the palm detector and the landmark model;
the C++ extractor converts the same two models to ONNX. The pose landmarker's
detector finds people for multi-person tracking (#67).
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
# Only its person detector is used. The lite bundle: smallest download.
POSE_LANDMARKER = MODELS_DIR / "pose_landmarker_lite.task"
POSE_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
            "pose_landmarker_lite/float16/1/pose_landmarker_lite.task")
POSE_SHA256 = "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a"
# Photos of people: pose.jpg first (tests/hands/test_pose_onnx.py); a man showing
# both hands, for the per-person palm crops (#67).
POSE_IMAGES = {
    "pose.jpg": "c8a830ed683c0276d713dd5aeda28f415f10cd6291972084a40d0d8b934ed62b",
    "male_full_height_hands.jpg": "8a7fe5be8b90d6078b09913ca28f7e5d342f8d3cde856ab4e3327d2970b887f8",
}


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
    for url, path, expected in ((URL, HAND_LANDMARKER, SHA256),
                                (POSE_URL, POSE_LANDMARKER, POSE_SHA256)):
        downloaded = fetch(url, path, expected)
        print(f"{'downloaded' if downloaded else 'up to date'}: {path}")
    for name, expected in {**TEST_IMAGES, **POSE_IMAGES}.items():
        fetch(IMAGE_URL + name, MODELS_DIR / name, expected)
    return 0


if __name__ == "__main__":
    sys.exit(main())
