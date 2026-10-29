"""Write golden inputs/outputs of normalize(), crop() and the hand pipeline
(decode_palms, weighted_nms, palm_roi, hand_landmarks, landmarks_roi, track),
extract.assign_slots and the pose detector; the C++ ports must match
them. Needs python/signstream/hands/get_models.py and convert_models.py.

    uv run python python/tests/golden/make_golden.py

Re-run only when one of them changes; commit the .npy files.
"""

from dataclasses import astuple
from pathlib import Path

import cv2
import numpy as np

from signstream.etl.extract import assign_slots
from signstream.etl.features import normalize
from signstream.hands.get_models import MODELS_DIR, POSE_IMAGES, TEST_IMAGES
from signstream.hands.hands_onnx import (
    DETECTOR_SIZE, HandPipeline, RotatedRect, crop, decode_palms, hand_landmarks, landmarks_roi,
    letterbox, palm_roi, to_image, weighted_nms,
)
from signstream.hands.pose_onnx import PoseDetector

HERE = Path(__file__).resolve().parent

CROP_SIZE = 32
# Detector letterbox; a rotated ROI partly outside the image (landmark model).
CROP_CASES = [(letterbox(64, 48), cv2.BORDER_CONSTANT),
              (RotatedRect(50, 20, 40, 30, 0.7), cv2.BORDER_REPLICATE)]


def hand(rng, x0, y0, w, h):
    """21 random points in [x0, x0+w] x [y0, y0+h] pixels, presence 1."""
    pts = np.zeros((21, 4), np.float32)
    pts[:, 0] = x0 + rng.random(21) * w
    pts[:, 1] = y0 + rng.random(21) * h
    pts[:, 2] = rng.normal(0, 0.1 * max(w, h), 21)
    pts[:, 3] = 1
    return pts


def golden_input() -> np.ndarray:
    """One frame per case in FORMAT.md, then random two-hand frames."""
    rng = np.random.default_rng(0)
    pairs = [
        (hand(rng, 150, 210, 110, 80), hand(rng, 330, 200, 90, 120)),  # two hands
        (hand(rng, 330, 200, 90, 120), hand(rng, 150, 210, 110, 80)),  # crossed: dx < 0
        (hand(rng, 150, 210, 110, 80), None),  # right hand only
        (None, hand(rng, 330, 200, 90, 120)),  # left hand only
        (None, None),  # no hands
        (hand(rng, 50, 50, 0.5, 0.4), hand(rng, 330, 200, 90, 120)),  # box < 1 px
        (hand(rng, -20, 400, 70, 100), hand(rng, 600, -10, 60, 60)),  # partly out of frame
    ]
    pairs += [(hand(rng, *rng.uniform(0, 500, 2), *rng.uniform(20, 200, 2)),
               hand(rng, *rng.uniform(0, 500, 2), *rng.uniform(20, 200, 2)))
              for _ in range(9)]
    out = np.zeros((len(pairs), 2, 21, 4), np.float32)
    for t, pair in enumerate(pairs):
        for s, h in enumerate(pair):
            if h is not None:
                out[t, s] = h
    return out


MIN_DETECTION = 0.5  # extract.DETECTION


def transforms(image: np.ndarray) -> list[np.ndarray]:
    """10 frames both languages make exactly: flips, quarter turns, halves."""
    h, w = image.shape[:2]
    turns = (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return [image, cv2.flip(image, 1), cv2.flip(image, 0), *(cv2.rotate(image, t) for t in turns),
            image[:, :w // 2], image[:, w // 2:], image[:h // 2], image[h // 2:]]


def pipeline_golden() -> dict[str, np.ndarray]:
    """The hand pipeline's steps on the transforms of each test photo.

    Palms in frame pixels, decoded ("palms") and after weighted NMS ("nms"):
    (n, 19) rows of box, 7 keypoints (x, y), score ("_out"); the count per frame
    ("_count"). Per palm after NMS: its ROI ("rois_out": cx, cy, w, h, rotation)
    and landmarks ("hands_out": 21 x (x, y, z) frame pixels, presence, P(right)),
    and the next frame's ROI from those landmarks ("tracks_out", as rois_out).
    """
    pipeline = HandPipeline.from_models()
    out = {"palms": ([], []), "nms": ([], [])}
    rois, hands = [], []
    for name in sorted(TEST_IMAGES):
        for frame in transforms(cv2.imread(str(MODELS_DIR / name))):
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rect = letterbox(frame.shape[1], frame.shape[0])
            raw_boxes, raw_scores = pipeline.detector.run(
                None, {"input_1": crop(rgb, rect, DETECTOR_SIZE)[None]})
            decoded = decode_palms(raw_boxes[0], raw_scores[0], pipeline.anchors, MIN_DETECTION)
            for key, (boxes, keypoints, scores) in (("palms", decoded),
                                                    ("nms", weighted_nms(*decoded))):
                rows, counts = out[key]
                rows.append(np.column_stack([to_image(boxes.reshape(-1, 2, 2), rect).reshape(-1, 4),
                                             to_image(keypoints, rect).reshape(-1, 14), scores]))
                counts.append(len(scores))
            for row in out["nms"][0][-1].astype(np.float32):  # as saved
                roi = palm_roi(row[:4], row[4:18].reshape(-1, 2))
                points, presence, right = hand_landmarks(pipeline.landmarker, rgb, roi)
                rois.append(astuple(roi))
                hands.append([*points.ravel(), presence, right])
    arrays = {name: array for key, (rows, counts) in out.items()
              for name, array in ((f"{key}_out", np.concatenate(rows).astype(np.float32)),
                                  (f"{key}_count", np.float32(counts)))}
    hands = np.float32(hands)
    tracks = [astuple(landmarks_roi(hand[:63].reshape(-1, 3))) for hand in hands]  # as saved
    return arrays | {"rois_out": np.float32(rois), "hands_out": hands,
                     "tracks_out": np.float32(tracks)}


def take(image: np.ndarray) -> list[np.ndarray]:
    """15 frames both languages make exactly: the photo moving by whole pixels
    (tracked), 2 black frames (both hands lost), moving again (found), its left
    half black (one hand lost), then whole twice (found while one is tracked:
    its palm scores below the tracked hand's, so the tracked palm must be
    dropped by IoU before keeping num_hands)."""
    def shifted(dx: int, dy: int) -> np.ndarray:
        out = np.zeros_like(image)
        out[dy:, dx:] = image[:image.shape[0] - dy, :image.shape[1] - dx]
        return out
    half = image.copy()
    half[:, :image.shape[1] // 2] = 0
    return ([shifted(3 * k, 2 * k) for k in range(6)] + [np.zeros_like(image)] * 2
            + [shifted(2 * k, k) for k in range(4)] + [half, image, image])


def tracking_golden() -> dict[str, np.ndarray]:
    """HandPipeline.track on take() of each test photo, a new pipeline per take:
    per hand 21 x (x, y, z) frame pixels and right (1/0) ("track_out"); per frame
    the hand count and whether the palm detector ran ("track_frames"), and the
    hands in slots ("track_slots", (2, 21, 4) per frame, from the saved hands)."""
    rows, frames = [], []
    for name in sorted(TEST_IMAGES):
        pipeline = HandPipeline.from_models()
        for frame in take(cv2.imread(str(MODELS_DIR / name))):
            detects = len(pipeline.tracked) < pipeline.num_hands  # track()'s condition
            hands = pipeline.track(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            rows += [[*points.ravel(), right > 0.5] for points, _, right in hands]
            frames.append([len(hands), detects])
    rows, frames = np.float32(rows), np.float32(frames)
    slots, row = [], 0
    for count, _ in frames.astype(int):
        hands = rows[row:row + count]
        row += count
        slots.append(assign_slots(hands[:, :63].reshape(-1, 21, 3),
                                  ["Right" if r else "Left" for r in hands[:, 63]]))
    return {"track_out": rows, "track_frames": frames, "track_slots": np.stack(slots)}


def pose_frames() -> list[np.ndarray]:
    """The transforms of pose.jpg, then three copies of its man side by side."""
    image = cv2.imread(str(MODELS_DIR / next(iter(POSE_IMAGES))))
    return transforms(image) + [np.hstack([image[230:667, 380:620]] * 3)]


def pose_golden() -> dict[str, np.ndarray]:
    """PoseDetector on pose_frames(): per person (n, 13) rows of face box, 4
    keypoints (x, y), score ("people_out"); the count per frame ("people_count")."""
    detector = PoseDetector.from_models()
    rows, counts = [], []
    for frame in pose_frames():
        boxes, keypoints, scores = detector(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        rows.append(np.column_stack([boxes, keypoints.reshape(-1, 8), scores]))
        counts.append(len(scores))
    return {"people_out": np.concatenate(rows).astype(np.float32),
            "people_count": np.float32(counts)}


if __name__ == "__main__":
    x = golden_input()
    np.save(HERE / "normalize_in.npy", x)
    np.save(HERE / "normalize_out.npy", normalize(x))
    image = np.random.default_rng(0).integers(0, 256, (48, 64, 3), np.uint8)  # RGB
    np.save(HERE / "crop_in.npy", image.astype(np.float32))
    np.save(HERE / "crop_out.npy", np.stack([crop(image, r, CROP_SIZE, b) for r, b in CROP_CASES]))
    steps = pipeline_golden() | tracking_golden() | pose_golden()
    for name, array in steps.items():
        np.save(HERE / f"{name}.npy", array)
    print(f"wrote {len(x)} frames, {len(CROP_CASES)} crops, {len(steps['palms_out'])} palms"
          f" and {len(steps['hands_out'])} hands in {len(steps['nms_count'])} frames to {HERE}")
