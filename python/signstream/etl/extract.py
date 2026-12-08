"""Python reference extractor: video -> (T, 2, 21, 4) landmarks (see docs/FORMAT.md).

    uv run python -m signstream.etl.extract   # data/manifest.csv -> data/landmarks/

Used for the baseline benchmark and the C++ parity test; training data comes
from the C++ extractor.
"""

import csv
import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from signstream.etl.shards import LANDMARKS_DIR, ShardWriter
from signstream.hands.get_models import HAND_LANDMARKER
from signstream.paths import ROOT

MANIFEST = ROOT / "data" / "manifest.csv"

# Detector settings; the C++ extractor must use the same (docs/FORMAT.md).
DETECTION = dict(num_hands=2, min_hand_detection_confidence=0.5,
                 min_hand_presence_confidence=0.5, min_tracking_confidence=0.5)


def assign_slots(points: np.ndarray, handedness: list[str]) -> np.ndarray:
    """Detected hands -> one (2, 21, 4) frame. Slot 0 = right hand, 1 = left.

    points: (n, 21, 3) pixels, n <= 2. handedness: MediaPipe label per hand.
    Two hands: smaller wrist x -> slot 0 (ties keep detection order).
    One hand: by handedness.
    """
    if len(points) == 2:
        slots = (0, 1) if points[0, 0, 0] <= points[1, 0, 0] else (1, 0)
    elif len(points) == 1:
        slots = (0,) if handedness[0] == "Right" else (1,)
    elif len(points) == 0:
        slots = ()
    else:
        raise ValueError(f"expected at most 2 hands, got {len(points)}")
    frame = np.zeros((2, 21, 4), np.float32)
    for hand, slot in zip(points, slots):
        frame[slot, :, :3] = hand
        frame[slot, :, 3] = 1
    return frame


def to_frame(result, shape: tuple) -> np.ndarray:
    """HandLandmarkerResult on an image of `shape` (h, w, ...) -> (2, 21, 4) pixels.

    z is scaled like x (by width).
    """
    height, width = shape[:2]
    points = np.array([[(p.x * width, p.y * height, p.z * width) for p in hand]
                       for hand in result.hand_landmarks], np.float32)
    handedness = [h[0].category_name for h in result.handedness]
    return assign_slots(points.reshape(-1, 21, 3), handedness)


def extract_take(path: Path, model: Path = HAND_LANDMARKER, times: dict | None = None) -> np.ndarray:
    """Video -> (T, 2, 21, 4) float32, one frame per video frame.

    VIDEO mode tracks hands across frames; timestamps come from the file's fps.
    times, if given, gains the seconds of each step (#44): decode, convert,
    hand models, to frame.
    """
    times = {} if times is None else times

    def lap(step: str, since: float) -> float:
        now = time.perf_counter()
        times[step] = times.get(step, 0.0) + now - since
        return now

    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or fps <= 0:
        raise OSError(f"cannot read video: {path}")
    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model)),
        running_mode=vision.RunningMode.VIDEO, **DETECTION
    )
    frames = []
    try:
        with vision.HandLandmarker.create_from_options(options) as landmarker:
            t = time.perf_counter()
            while (frame := cap.read()[1]) is not None:
                t = lap("decode", t)
                image = mp.Image(mp.ImageFormat.SRGB, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                t = lap("convert", t)
                result = landmarker.detect_for_video(image, round(len(frames) * 1000 / fps))
                t = lap("hand models", t)
                frames.append(to_frame(result, frame.shape))
                t = lap("to frame", t)
    finally:
        cap.release()
    return np.array(frames, np.float32).reshape(-1, 2, 21, 4)


def extract_all(manifest: Path, root: Path, out_dir: Path, times: dict | None = None) -> int:
    """Extract every manifest take into shards under out_dir. Returns the take count.

    Takes go in manifest order, one at a time (the single-process baseline).
    Paths in the manifest are relative to root. times: as extract_take, plus write.
    """
    with manifest.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    with ShardWriter(out_dir) as writer:
        for i, r in enumerate(rows, 1):
            frames = extract_take(root / r["path"], times=times)
            start = time.perf_counter()
            writer.add(r["take_id"], frames)
            if times is not None:
                times["write"] = times.get("write", 0.0) + time.perf_counter() - start
            print(f"[{i}/{len(rows)}] {r['take_id']}", flush=True)
    return len(rows)


def main() -> int:
    for path, hint in ((MANIFEST, "build_manifest.py"), (HAND_LANDMARKER, "get_models.py")):
        if not path.is_file():
            print(f"error: {path} not found, run {hint} first", file=sys.stderr)
            return 1
    n = extract_all(MANIFEST, ROOT, LANDMARKS_DIR)
    print(f"wrote {n} takes to {LANDMARKS_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
