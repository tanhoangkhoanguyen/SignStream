"""MediaPipe's hand pipeline around the ONNX models (docs/MODELS.md), in numpy.

Prototype for the C++ port: each step follows MediaPipe v1.1.0's graph and
calculators, so the C++ code can be checked against it step by step. Runtime
is the two model runs (~6 + ~4 ms); the numpy steps here take < 1 ms.

Spec (MediaPipe v1.1.0, mediapipe/): hand_detector_graph.cc for the options;
ssd_anchors_calculator.cc (ssd_anchors), image_to_tensor_converter_opencv.cc
and image_to_tensor_utils.cc (letterbox, crop, to_image),
tensors_to_detections_calculator.cc (decode_palms),
non_max_suppression_calculator.cc (weighted_nms), detections_to_rects_calculator.cc
and rect_transformation_calculator.cc (rotation, transform_rect, palm_roi),
hand_landmarks_detector_graph.cc, tensors_to_landmarks_calculator.cc and
landmark_projection_calculator.cc (hand_landmarks), hand_landmarker_graph.cc and
hand_landmarks_deduplication_calculator.cc (HandPipeline, deduplicate),
hand_landmarks_to_rect_calculator.cc (landmarks_roi), hand_association_calculator.cc
and util/rectangle_util.cc (HandPipeline.track).

## References

- Liu et al., SSD: Single Shot MultiBox Detector, ECCV 2016: anchor offsets (https://arxiv.org/abs/1512.02325)
- Bazarevsky et al., BlazeFace: Sub-millisecond Neural Face Detection on Mobile GPUs, 2019: 1:1 anchors, weighted NMS (https://arxiv.org/abs/1907.05047)
"""

from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from signstream.hands.get_models import MODELS_DIR

DETECTOR_SIZE = 192
# SsdAnchorsCalculator options from hand_detector_graph.cc. Each layer has
# aspect ratio 1.0 plus the interpolated scale (proto default 1.0): 2 anchors
# per cell. Anchor size is fixed at 1, so only centers matter.
STRIDES = (8, 16, 16, 16)
ANCHORS_PER_LAYER = 2


def ssd_anchors(size: int = DETECTOR_SIZE, strides: tuple[int, ...] = STRIDES) -> np.ndarray:
    """Create 2016 fixed reference points (x, y) for decoding detector outputs.

    The model predicts positions relative to these anchors. The decoding step
    combines prediction i with anchor i to locate its box/keypoints.

    This function does not detect hands or crop/rotate images. Anchors depend
    only on the model configuration, so create them once and reuse every frame.
    """
    out = []

    # Group consecutive layers sharing a stride: one at 8, three at 16.
    # These settings must match the pretrained model.
    for stride, layers in groupby(strides):
        # Cells per grid side, rounded up 192/8 = 24; 192/16 = 12.
        n = -(-size // stride)

        # Cell-center coordinates in [0, 1].
        # Adding 0.5 places each point at the center, rather than the edge.
        c = (np.arange(n) + 0.5) / n

        # Build a grid of reference points covering the image.
        y, x = np.meshgrid(c, c, indexing="ij")

        # Multiple predictions share each center:
        # stride 8: 1 layer × 2 = 2 anchors per cell;
        # stride 16: 3 layers × 2 = 6 anchors per cell.
        per_cell = len(list(layers)) * ANCHORS_PER_LAYER

        # Pair x/y coordinates, flatten in row order, and repeat each center
        # to match the number and ordering of the model's predictions.
        out.append(np.repeat(
            np.stack([x, y], -1).reshape(-1, 2),
            per_cell,
            axis=0,
        ))

    # Return (2016, 2) float32: 24×24×2 + 12×12×6 = 2016 anchors.
    return np.concatenate(out).astype(np.float32)


@dataclass
class RotatedRect:
    """Image region in pixels; rotation in radians, positive = clockwise on screen."""
    cx: float
    cy: float
    w: float
    h: float
    rotation: float = 0.0


def letterbox(width: int, height: int) -> RotatedRect:
    """The whole image padded to a centered square (keep_aspect_ratio in the detector)."""
    return RotatedRect(width / 2, height / 2, max(width, height), max(width, height))


def crop(image: np.ndarray, rect: RotatedRect, size: int,
         border: int = cv2.BORDER_CONSTANT) -> np.ndarray:
    """RGB uint8 image -> (size, size, 3) float32 in [0, 1].

    As MediaPipe's OpenCV ImageToTensor: rect corners -> output corners,
    perspective warp, bilinear. Outside the image is 0 (detector) or the
    nearest edge pixel with cv2.BORDER_REPLICATE (landmark model).
    """
    # Degrees as MediaPipe: rotation * 180.f in float32, / M_PI in float64.
    degrees = float(np.float32(rect.rotation) * np.float32(180)) / np.pi
    src = cv2.boxPoints((
        (rect.cx, rect.cy),
        (rect.w, rect.h),
        degrees
    ))
    dst = np.float32([
        [0, size], [0, 0], [size, 0], [size, size]
    ])
    out = cv2.warpPerspective(
        image,
        cv2.getPerspectiveTransform(src, dst),
        (size, size),
        flags=cv2.INTER_LINEAR,
        borderMode=border
    )
    return out.astype(np.float32) / 255


# TensorsToDetectionsCalculator options from hand_detector_graph.cc.
DETECTOR_SCALE = 192.0  # raw offsets are in detector input pixels
SCORE_CLIP = 100.0      # logits clipped before the sigmoid
N_KEYPOINTS = 7         # palm keypoints: 0 = wrist center, 2 = middle finger MCP


def decode_palms(raw_boxes: np.ndarray, raw_scores: np.ndarray, anchors: np.ndarray,
                 min_score: float, scale: float = DETECTOR_SCALE
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Palm detector outputs -> boxes (n, 4) as xmin, ymin, xmax, ymax, keypoints
    (n, 7, 2) and scores (n,); coordinates in [0, 1] of the detector input.

    raw_boxes (2016, 18) per anchor: box x, y, w, h, then 7 keypoints (x, y).
    Keeps anchors scoring at least min_score with a non-negative box size.
    Other SSD detectors (pose_onnx): K keypoints per row, offsets in pixels of
    a scale x scale input.
    """
    # float64: exp(100) overflows float32 (MediaPipe's C++ just gets inf -> 0).
    logits = np.clip(raw_scores[:, 0].astype(np.float64), -SCORE_CLIP, SCORE_CLIP)
    scores = 1 / (1 + np.exp(-logits))
    # Filter first: only a few dozen of the 2016 anchors pass (4x faster).
    keep = np.flatnonzero((scores >= min_score) & (raw_boxes[:, 2:4] >= 0).all(axis=1))
    raw, anchors = raw_boxes[keep] / scale, anchors[keep]
    center, half = raw[:, :2] + anchors, raw[:, 2:4] / 2  # anchor size is 1
    boxes = np.concatenate([center - half, center + half], axis=1)
    keypoints = raw[:, 4:].reshape(-1, (raw_boxes.shape[1] - 4) // 2, 2) + anchors[:, None]
    return boxes, keypoints, scores[keep]


def to_image(points: np.ndarray, rect: RotatedRect) -> np.ndarray:
    """(..., 2) points in [0, 1] of a crop of rect -> image pixels.

    The inverse of crop(), as MediaPipe's projection matrix.
    """
    c, s = np.cos(rect.rotation), np.sin(rect.rotation)
    dx = (points[..., 0] - 0.5) * rect.w
    dy = (points[..., 1] - 0.5) * rect.h
    return np.stack([rect.cx + c * dx - s * dy, rect.cy + s * dx + c * dy], axis=-1)


NMS_IOU = 0.3  # NonMaxSuppressionCalculator: IoU, WEIGHTED, min_suppression_threshold


def iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """IoU of one (4,) box with (n, 4) boxes, all xmin, ymin, xmax, ymax; 0 if no area."""
    inter = np.prod(np.clip(np.minimum(box[2:], boxes[:, 2:]) - np.maximum(box[:2], boxes[:, :2]),
                            0, None), axis=1)
    union = np.prod(box[2:] - box[:2]) + np.prod(boxes[:, 2:] - boxes[:, :2], axis=1) - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def weighted_nms(boxes: np.ndarray, keypoints: np.ndarray, scores: np.ndarray,
                 max_iou: float = NMS_IOU) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Merge overlapping palms (BlazeFace's blending), highest score first.

    Each output averages the boxes and keypoints overlapping the best remaining
    palm by more than max_iou, weighted by score, and keeps the best score.
    """
    order = np.argsort(-scores, kind="stable")
    boxes, keypoints, scores = boxes[order], keypoints[order], scores[order]
    out = []
    remaining = np.arange(len(scores))
    while len(remaining):
        best = remaining[0]
        merged = iou(boxes[best], boxes[remaining]) > max_iou  # includes best itself
        if not merged.any():  # zero-area best box: MediaPipe keeps it and stops
            out.append((boxes[best], keypoints[best], scores[best]))
            break
        group = remaining[merged]
        w = scores[group] / scores[group].sum()
        out.append((w @ boxes[group], np.tensordot(w, keypoints[group], 1), scores[best]))
        remaining = remaining[~merged]
    return (np.array([o[0] for o in out]).reshape(-1, 4),
            np.array([o[1] for o in out]).reshape(-1, keypoints.shape[1], 2),
            np.array([o[2] for o in out]))


# DetectionsToRects + RectTransformation options from hand_detector_graph.cc.
# The target angle is set with set_rotation_vector_target_angle(90), a field in
# radians: 90 rad, i.e. ~116.6 deg after normalizing, not 90 deg (likely meant
# degrees). Kept as MediaPipe runs it: vs MediaPipe, 0.1 px mean error with
# 90 rad, 3.3 px with pi/2 (tests/test_hands_parity.py).
PALM_TARGET_ANGLE = 90.0
PALM_SCALE = 2.6
PALM_SHIFT_Y = -0.5


def normalize_radians(angle: float) -> float:
    """Angle in [-pi, pi)."""
    return angle - 2 * np.pi * np.floor((angle + np.pi) / (2 * np.pi))


def rotation(start: np.ndarray, end: np.ndarray, target: float) -> float:
    """Rotation that turns the start -> end vector (pixels) to the target angle."""
    return normalize_radians(target - np.arctan2(-(end[1] - start[1]), end[0] - start[0]))


def transform_rect(rect: RotatedRect, scale: float, shift_y: float) -> RotatedRect:
    """Shift along the rect's own y axis by shift_y * h, then square on the long
    side and scale (RectTransformationCalculator, square_long, pixels)."""
    c, s = np.cos(rect.rotation), np.sin(rect.rotation)
    side = max(rect.w, rect.h) * scale
    return RotatedRect(rect.cx - rect.h * shift_y * s, rect.cy + rect.h * shift_y * c,
                       side, side, rect.rotation)


def palm_roi(box: np.ndarray, keypoints: np.ndarray,
             target: float = PALM_TARGET_ANGLE) -> RotatedRect:
    """Palm box (xmin, ymin, xmax, ymax) and keypoints in image pixels -> hand ROI,
    rotated so wrist -> middle finger MCP points to the target angle."""
    rect = RotatedRect((box[0] + box[2]) / 2, (box[1] + box[3]) / 2, box[2] - box[0],
                       box[3] - box[1], rotation(keypoints[0], keypoints[2], target))
    return transform_rect(rect, PALM_SCALE, PALM_SHIFT_Y)


# HandLandmarksToRect + RectTransformation options (hand_landmarks_detector_graph.cc):
# the next frame's ROI from the wrist, finger base and MCP landmarks.
TRACK_LANDMARKS = [0, 1, 2, 3, 5, 6, 9, 10, 13, 14, 17, 18]
TRACK_SCALE = 2.0
TRACK_SHIFT_Y = -0.1
FLT_MIN = float(np.finfo(np.float32).tiny)  # MediaPipe's start for each max


def landmarks_roi(points: np.ndarray) -> RotatedRect:
    """Hand landmarks (21, 2+) in pixels -> ROI for the next frame.

    Rotated so wrist -> middle of the middle MCP and (index MCP + ring MCP) / 2
    points up; bounds of TRACK_LANDMARKS in that rotated frame, then squared,
    scaled and shifted toward the fingers.
    """
    p = points[TRACK_LANDMARKS, :2]
    angle = rotation(p[0], ((p[4] + p[8]) / 2 + p[6]) / 2, np.pi / 2)
    # MediaPipe starts each max at FLT_MIN (smallest positive float), not -inf.
    center = (np.maximum(p.max(axis=0), FLT_MIN) + p.min(axis=0)) / 2
    c, s = np.cos(-angle), np.sin(-angle)  # into the rect's frame
    d = p - center
    q = np.stack([d[:, 0] * c - d[:, 1] * s, d[:, 0] * s + d[:, 1] * c], axis=1)
    hi, lo = np.maximum(q.max(axis=0), FLT_MIN), q.min(axis=0)
    mid = (hi + lo) / 2
    c, s = np.cos(angle), np.sin(angle)  # back to the image
    rect = RotatedRect(center[0] + mid[0] * c - mid[1] * s, center[1] + mid[0] * s + mid[1] * c,
                       hi[0] - lo[0], hi[1] - lo[1], angle)
    return transform_rect(rect, TRACK_SCALE, TRACK_SHIFT_Y)


def bounds_box(rect: RotatedRect) -> np.ndarray:
    """xmin, ymin, xmax, ymax of the rect, rotation ignored (rectangle_util ToRectangle)."""
    return np.array([rect.cx - rect.w / 2, rect.cy - rect.h / 2,
                     rect.cx + rect.w / 2, rect.cy + rect.h / 2])


# Landmark model (hand_landmarks_detector_graph.cc): crop without letterbox,
# border unspecified = replicate; z normalized by 224 and kLandmarksNormalizeZ.
LANDMARK_SIZE = 224
LANDMARK_Z_NORM = 0.4


def hand_landmarks(session, image: np.ndarray, roi: RotatedRect
                   ) -> tuple[np.ndarray, float, float]:
    """Run the landmark model on a hand ROI.

    Returns 21 landmarks (x, y, z) in image pixels (z scaled like x, as
    docs/FORMAT.md), the presence score and P(right hand). session is an
    onnxruntime session of models/hand_landmarks_detector.onnx.
    """
    x = crop(image, roi, LANDMARK_SIZE, cv2.BORDER_REPLICATE)[None]
    raw, presence, right, _ = session.run(None, {"input_1": x})
    raw = raw.reshape(-1, 3) / LANDMARK_SIZE
    points = np.empty_like(raw)
    points[:, :2] = to_image(raw[:, :2], roi)
    points[:, 2] = raw[:, 2] / LANDMARK_Z_NORM * roi.w  # LandmarkProjection: z like x
    return points, float(presence.item()), float(right.item())


# HandLandmarksDeduplicationCalculator (hand_landmarker_graph.cc).
DEDUP_DISTANCE_RATIO = 0.2  # landmarks match if closer than 0.2 x the larger baseline
DEDUP_MIN_MATCHED = 10      # of 21 landmarks
DEDUP_MIN_IOU = 0.2         # of the landmark bounds


def baseline(points: np.ndarray) -> float:
    """Hand size in pixels: longest side of wrist / index MCP / pinky MCP."""
    a, b, c = points[[0, 5, 17], :2]
    return max(np.linalg.norm(a - b), np.linalg.norm(b - c), np.linalg.norm(c - a))


def bounds(points: np.ndarray) -> np.ndarray:
    """xmin, ymin, xmax, ymax of the landmarks."""
    return np.concatenate([points[:, :2].min(axis=0), points[:, :2].max(axis=0)])


def same_hand(a: np.ndarray, b: np.ndarray) -> bool:
    """Two (21, 3) landmark sets in pixels are one hand: at least DEDUP_MIN_MATCHED
    landmarks close together and bounds overlapping by IoU > DEDUP_MIN_IOU."""
    close = (np.linalg.norm(a[:, :2] - b[:, :2], axis=1)
             < DEDUP_DISTANCE_RATIO * max(baseline(a), baseline(b)))
    return close.sum() >= DEDUP_MIN_MATCHED and iou(bounds(a), bounds(b)[None])[0] > DEDUP_MIN_IOU


def deduplicate(hands: list) -> list:
    """Drop each hand that is the same hand as an earlier kept one, in order.

    hands: (landmarks (21, 3) pixels, ...) tuples.
    """
    kept = []
    for hand in hands:
        if not any(same_hand(hand[0], other[0]) for other in kept):
            kept.append(hand)
    return kept


class HandPipeline:
    """MediaPipe's HandLandmarker: IMAGE mode (__call__, palm detector on every
    image) or VIDEO mode (track, one call per frame in order).

    detector / landmarker: onnxruntime sessions of the two models (or anything
    with the same run()); see from_models(). Thresholds as docs/FORMAT.md.
    """

    def __init__(self, detector, landmarker, num_hands: int = 2, min_detection: float = 0.5,
                 min_presence: float = 0.5, min_tracking: float = 0.5,
                 target_angle: float = PALM_TARGET_ANGLE):
        self.detector, self.landmarker = detector, landmarker
        self.num_hands, self.min_detection, self.min_presence = num_hands, min_detection, min_presence
        self.min_tracking, self.target_angle = min_tracking, target_angle
        self.anchors = ssd_anchors()  # once, not per image
        self.tracked: list[RotatedRect] = []  # VIDEO mode: ROIs from the last frame

    @classmethod
    def from_models(cls, models_dir: Path = MODELS_DIR, **kwargs) -> "HandPipeline":
        def session(name):
            return ort.InferenceSession(str(models_dir / f"{name}.onnx"),
                                        providers=["CPUExecutionProvider"])
        return cls(session("hand_detector"), session("hand_landmarks_detector"), **kwargs)

    def palm_rois(self, image: np.ndarray) -> list[RotatedRect]:
        """Hand ROIs from the palm detector, best first, at most num_hands."""
        h, w = image.shape[:2]
        rect = letterbox(w, h)
        raw_boxes, raw_scores = self.detector.run(
            None, {"input_1": crop(image, rect, DETECTOR_SIZE)[None]})
        boxes, keypoints, _ = weighted_nms(
            *decode_palms(raw_boxes[0], raw_scores[0], self.anchors, self.min_detection))
        boxes = to_image(boxes[:self.num_hands].reshape(-1, 2, 2), rect).reshape(-1, 4)
        keypoints = to_image(keypoints[:self.num_hands], rect)
        return [palm_roi(b, k, self.target_angle) for b, k in zip(boxes, keypoints)]

    def __call__(self, image: np.ndarray) -> list[tuple[np.ndarray, float, float]]:
        """RGB uint8 image -> per hand (landmarks (21, 3) pixels, presence, P(right))."""
        return self.landmarks(image, self.palm_rois(image))

    def track(self, image: np.ndarray) -> list[tuple[np.ndarray, float, float]]:
        """As __call__, in VIDEO mode: the hands found in the last frame give
        their ROIs, and the palm detector runs only while fewer than num_hands
        are tracked. Then the palms come first and a tracked ROI is added unless
        it overlaps one by IoU > min_tracking (bounds, rotation ignored).
        MediaPipe does it the other way round, which drops a hand touching a
        tracked one (their ROIs overlap by up to 0.69 IoU)."""
        rois = list(self.tracked)
        if len(rois) < self.num_hands:
            rois = self.palm_rois(image)
            boxes = np.array([bounds_box(r) for r in rois]).reshape(-1, 4)
            rois += [t for t in self.tracked
                     if not (iou(bounds_box(t), boxes) > self.min_tracking).any()]
        hands = self.landmarks(image, rois[:self.num_hands])
        self.tracked = [landmarks_roi(hand[0]) for hand in hands]
        return hands

    def landmarks(self, image: np.ndarray, rois: list[RotatedRect]
                  ) -> list[tuple[np.ndarray, float, float]]:
        """Hands in the ROIs that pass min_presence, duplicates dropped."""
        hands = (hand_landmarks(self.landmarker, image, roi) for roi in rois)
        return deduplicate([hand for hand in hands if hand[1] > self.min_presence])
