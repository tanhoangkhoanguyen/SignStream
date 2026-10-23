"""HandPipeline (ONNX) matches MediaPipe's HandLandmarker in IMAGE mode (#53).

Run on MediaPipe's test photos, letterboxed to the recording size (640x480).
"""

import cv2
import mediapipe as mp
import numpy as np
import pytest
from mediapipe.tasks.python import BaseOptions, vision

from extract import DETECTION, assign_slots, to_frame
from get_models import HAND_LANDMARKER, MODELS_DIR, TEST_IMAGES
from hands_onnx import HandPipeline
from record import HEIGHT, WIDTH

MAX_MEAN_ERROR = 2.0  # px, mean landmark (x, y) distance per hand

PATHS = [MODELS_DIR / name for name in TEST_IMAGES]
MODELS = [MODELS_DIR / f"{name}.onnx" for name in ("hand_detector", "hand_landmarks_detector")]
pytestmark = pytest.mark.skipif(
    not all(p.is_file() for p in [HAND_LANDMARKER, *PATHS, *MODELS]),
    reason="run python/get_models.py and python/convert_models.py",
)


def recording_frame(path) -> np.ndarray:
    """Photo -> RGB WIDTH x HEIGHT, scaled to fit and padded with black."""
    image = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    scale = min(WIDTH / image.shape[1], HEIGHT / image.shape[0])
    image = cv2.resize(image, (round(image.shape[1] * scale), round(image.shape[0] * scale)),
                       interpolation=cv2.INTER_AREA)
    dy, dx = HEIGHT - image.shape[0], WIDTH - image.shape[1]
    return cv2.copyMakeBorder(image, dy // 2, dy - dy // 2, dx // 2, dx - dx // 2,
                              cv2.BORDER_CONSTANT)


@pytest.fixture(scope="module")
def frames():
    """(ours, MediaPipe) (2, 21, 4) frame per photo."""
    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(HAND_LANDMARKER)),
        running_mode=vision.RunningMode.IMAGE, **DETECTION)
    pipeline = HandPipeline.from_models()
    out = []
    with vision.HandLandmarker.create_from_options(options) as landmarker:
        for path in PATHS:
            image = recording_frame(path)
            hands = pipeline(image)
            ours = assign_slots(np.array([h[0] for h in hands]).reshape(-1, 21, 3),
                                ["Right" if h[2] > 0.5 else "Left" for h in hands])
            out.append((ours, to_frame(landmarker.detect(mp.Image(mp.ImageFormat.SRGB, image)),
                                       image.shape)))
    return out


def test_finds_the_same_hands_as_mediapipe(frames):
    for ours, theirs in frames:
        assert theirs[:, 0, 3].sum() == 2  # both photos show two hands
        np.testing.assert_array_equal(ours[..., 3], theirs[..., 3])


def test_landmarks_match_mediapipe(frames):
    for ours, theirs in frames:
        present = theirs[:, 0, 3] == 1
        error = np.linalg.norm(ours[present, :, :2] - theirs[present, :, :2], axis=-1)
        assert (error.mean(axis=1) < MAX_MEAN_ERROR).all()
