"""HandPipeline (ONNX) matches MediaPipe's HandLandmarker in IMAGE mode (#53)
and VIDEO mode (#20).

Run on MediaPipe's test photos, letterboxed to the recording size (640x480).
"""

import cv2
import mediapipe as mp
import numpy as np
import pytest
from mediapipe.tasks.python import BaseOptions, vision

from signstream.data.record import HEIGHT, WIDTH
from signstream.etl.extract import DETECTION, assign_slots, to_frame
from signstream.hands.get_models import HAND_LANDMARKER, MODELS_DIR, TEST_IMAGES
from signstream.hands.hands_onnx import HandPipeline

# px, mean landmark (x, y) distance per hand. #53 asks for 2; measured 0.1. A
# tracking ROI not shifted toward the fingers is already off by 2 px.
MAX_MEAN_ERROR = 0.5

PATHS = [MODELS_DIR / name for name in TEST_IMAGES]
MODELS = [MODELS_DIR / f"{name}.onnx" for name in ("hand_detector", "hand_landmarks_detector")]
pytestmark = pytest.mark.skipif(
    not all(p.is_file() for p in [HAND_LANDMARKER, *PATHS, *MODELS]),
    reason="run signstream.hands.get_models and convert_models (README)",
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


def expect_same(ours, theirs):
    np.testing.assert_array_equal(ours[..., 3], theirs[..., 3])
    present = theirs[:, 0, 3] == 1
    error = np.linalg.norm(ours[present, :, :2] - theirs[present, :, :2], axis=-1)
    assert (error.mean(axis=1) < MAX_MEAN_ERROR).all(), error.mean(axis=1)


def test_landmarks_match_mediapipe(frames):
    for ours, theirs in frames:
        expect_same(ours, theirs)


def shifted(image: np.ndarray, dx: int, dy: int) -> np.ndarray:
    return cv2.warpAffine(image, np.float32([[1, 0, dx], [0, 1, dy]]), image.shape[1::-1])


class CountingSession:
    """An onnxruntime session that counts its runs."""

    def __init__(self, session):
        self.session, self.runs = session, 0

    def run(self, *args):
        self.runs += 1
        return self.session.run(*args)


def test_tracking_matches_mediapipe_video_mode():
    """A take per photo: hands moving (tracked), 2 black frames (lost), back (found)."""
    for path in PATHS:
        image = recording_frame(path)
        take = ([shifted(image, 3 * k, 2 * k) for k in range(6)] + [np.zeros_like(image)] * 2
                + [shifted(image, -2 * k, k) for k in range(4)])
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(HAND_LANDMARKER)),
            running_mode=vision.RunningMode.VIDEO, **DETECTION)
        pipeline = HandPipeline.from_models()
        pipeline.detector = CountingSession(pipeline.detector)
        with vision.HandLandmarker.create_from_options(options) as landmarker:
            for t, frame in enumerate(take):
                hands = pipeline.track(frame)
                ours = assign_slots(np.array([h[0] for h in hands]).reshape(-1, 21, 3),
                                    ["Right" if h[2] > 0.5 else "Left" for h in hands])
                result = landmarker.detect_for_video(mp.Image(mp.ImageFormat.SRGB, frame), t * 33)
                expect_same(ours, to_frame(result, frame.shape))
        # First frame; second black frame (both hands lost on the first); back.
        assert pipeline.detector.runs == 3
