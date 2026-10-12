"""Python reference extractor: video -> (T, 2, 21, 4) landmarks (see docs/FORMAT.md).

Used for the baseline benchmark and the C++ parity test; training data comes
from the C++ extractor.
"""

from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from get_models import HAND_LANDMARKER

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


def extract_take(path: Path, model: Path = HAND_LANDMARKER) -> np.ndarray:
    """Video -> (T, 2, 21, 4) float32, one frame per video frame.

    VIDEO mode tracks hands across frames; timestamps come from the file's fps.
    """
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
            while (frame := cap.read()[1]) is not None:
                image = mp.Image(mp.ImageFormat.SRGB, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                result = landmarker.detect_for_video(image, round(len(frames) * 1000 / fps))
                frames.append(to_frame(result, frame.shape))
    finally:
        cap.release()
    return np.array(frames, np.float32).reshape(-1, 2, 21, 4)
