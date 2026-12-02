"""Tests for hands_onnx: MediaPipe's hand pipeline around the ONNX models."""

import warnings

import cv2
import numpy as np
import pytest

from signstream.hands import hands_onnx
from signstream.hands.hands_onnx import (
    PALM_TARGET_ANGLE, HandPipeline, RotatedRect, baseline, crop, decode_palms, deduplicate,
    hand_landmarks, iou, letterbox, normalize_radians, palm_roi, rotation, same_hand, ssd_anchors,
    to_image, transform_rect, weighted_nms,
)


def test_anchor_count_matches_the_model():
    assert ssd_anchors().shape == (2016, 2)  # palm detector outputs 2016 boxes


def test_anchor_layout():
    a = ssd_anchors()
    # Stride 8: 24x24 cells, 2 anchors each; cells row by row, x fastest.
    np.testing.assert_allclose(a[:4], [[0.5 / 24, 0.5 / 24]] * 2 + [[1.5 / 24, 0.5 / 24]] * 2)
    np.testing.assert_allclose(a[2 * 24], [0.5 / 24, 1.5 / 24])  # second row
    np.testing.assert_allclose(a[1151], [23.5 / 24, 23.5 / 24])
    # Three stride-16 layers merged: 12x12 cells, 6 anchors each.
    np.testing.assert_allclose(a[1152:1159], [[0.5 / 12, 0.5 / 12]] * 6 + [[1.5 / 12, 0.5 / 12]])
    np.testing.assert_allclose(a[-1], [11.5 / 12, 11.5 / 12])


def image(w, h, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)


def test_crop_of_the_whole_image_is_the_image():
    img = image(16, 16)
    np.testing.assert_array_equal(crop(img, RotatedRect(8, 8, 16, 16), 16), img / np.float32(255))


def test_letterbox_pads_the_short_side_with_zeros_on_both_ends():
    img = np.full((4, 8, 3), 255, np.uint8)  # landscape 8x4
    rect = letterbox(8, 4)
    assert (rect.cx, rect.cy, rect.w, rect.h) == (4, 2, 8, 8)
    out = crop(img, rect, 8)
    assert (out[:2] == 0).all() and (out[6:] == 0).all() and (out[2:6] == 1).all()


def test_rotation_turns_a_hand_pointing_right_upright():
    # A bright marker right of center (the fingers of a hand pointing right).
    img = np.zeros((16, 16, 3), np.uint8)
    img[7:9, 12:15] = 255
    out = crop(img, RotatedRect(8, 8, 16, 16, np.pi / 2), 16)
    ys, xs = np.nonzero(out[..., 0] > 0.5)
    assert ys.max() < 5 and 6 <= xs.min() and xs.max() <= 9  # now above center


def test_crop_resamples_bilinearly():
    img = np.zeros((2, 2, 3), np.uint8)
    img[:, 1] = 255  # black | white
    row = crop(img, RotatedRect(1, 1, 2, 2), 8)[4, :, 0]
    assert ((row > 0) & (row < 1)).any()  # blended across the edge, not nearest


def raw_detector(n=2016):
    """Detector outputs that decode to nothing: all logits very negative."""
    return np.zeros((n, 18), np.float32), np.full((n, 1), -50, np.float32)


def test_decode_box_and_keypoints_relative_to_the_anchor():
    anchors = ssd_anchors()
    boxes, scores = raw_detector()
    i = 1200
    boxes[i, :4] = [19.2, -9.6, 38.4, 19.2]  # offset (0.1, -0.05), size 0.2 x 0.1 of 192
    boxes[i, 4:6] = [-19.2, 9.6]             # keypoint 0
    scores[i] = 0                            # sigmoid 0.5: kept at min_score 0.5
    b, k, s = decode_palms(boxes, scores, anchors, 0.5)
    cx, cy = anchors[i]
    np.testing.assert_allclose(b, [[cx, cy - 0.1, cx + 0.2, cy]], atol=1e-6)
    np.testing.assert_allclose(k[0, 0], [cx - 0.1, cy + 0.05], atol=1e-6)
    np.testing.assert_allclose(k[0, 1:], np.tile(anchors[i], (6, 1)), atol=1e-6)
    np.testing.assert_allclose(s, [0.5])


def test_decode_drops_low_scores_and_negative_sizes():
    boxes, scores = raw_detector()
    scores[[3, 4, 5], 0] = [2.0, -0.01, 2.0]  # 0.88 kept, 0.4975 dropped
    boxes[5, 2] = -1                         # negative width dropped
    _, _, s = decode_palms(boxes, scores, ssd_anchors(), 0.5)
    np.testing.assert_allclose(s, [1 / (1 + np.exp(-2.0))])


def test_decode_clips_logits_so_exp_does_not_overflow():
    boxes, scores = raw_detector()
    scores[0], scores[1] = -1e4, 1e4
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # overflow in exp would raise
        _, _, s = decode_palms(boxes, scores, ssd_anchors(), 0.5)
    np.testing.assert_allclose(s, [1.0])


def test_to_image_maps_letterbox_corners():
    rect = letterbox(640, 480)
    np.testing.assert_allclose(to_image(np.array([[0.5, 0.5], [0, 0], [1, 1]]), rect),
                               [[320, 240], [0, -80], [640, 560]])


@pytest.mark.parametrize("rotation", [0.0, np.pi / 2, 0.7, -2.0])
def test_to_image_inverts_crop(rotation):
    img = np.zeros((120, 160, 3), np.uint8)
    img[50, 100] = 255  # a single bright pixel
    rect = RotatedRect(90, 60, 80, 80, rotation)
    out = crop(img, rect, 160)[..., 0]
    v, u = np.unravel_index(out.argmax(), out.shape)
    x, y = to_image(np.array([(u + 0.5) / 160, (v + 0.5) / 160]), rect)
    assert abs(x - 100.5) < 1 and abs(y - 50.5) < 1  # pixel centers


def palms(*boxes_scores):
    """Boxes and scores -> (boxes, keypoints, scores); keypoint k = box corner + k."""
    boxes = np.array([b for b, _ in boxes_scores], np.float64)
    keypoints = boxes[:, None, :2] + np.arange(7)[None, :, None]
    return boxes, keypoints, np.array([s for _, s in boxes_scores])


def test_iou():
    box = np.array([0, 0, 2, 2.0])
    np.testing.assert_allclose(iou(box, np.array([[0, 0, 2, 2], [1, 0, 3, 2], [2, 2, 3, 3],
                                                  [5, 5, 5, 5.0]])), [1, 1 / 3, 0, 0])


def test_nms_blends_overlapping_palms_by_score():
    # IoU 1/3 > 0.3: merged, weights 0.75 / 0.25; score stays the best one.
    b, k, s = weighted_nms(*palms(([1, 0, 3, 2], 0.6), ([0, 0, 2, 2], 0.2)))
    np.testing.assert_allclose(b, [[0.75, 0, 2.75, 2]])
    np.testing.assert_allclose(k[0, :, 0], 0.75 + np.arange(7))
    np.testing.assert_allclose(s, [0.6])


def test_nms_keeps_separate_palms_best_first():
    # IoU 0.25 <= 0.3: two hands, sorted by score.
    b, _, s = weighted_nms(*palms(([0, 0, 2, 2], 0.6), ([1.2, 0, 3.2, 2], 0.9)))
    np.testing.assert_allclose(b, [[1.2, 0, 3.2, 2], [0, 0, 2, 2]])
    np.testing.assert_allclose(s, [0.9, 0.6])


def test_nms_merges_against_the_best_box_only():
    # c overlaps b but not the best box a: b merges into a, c stays separate.
    b, _, s = weighted_nms(*palms(([0, 0, 2, 2], 0.9), ([0.5, 0, 2.5, 2], 0.8),
                                  ([2.2, 0, 4.2, 2], 0.7)))
    assert len(s) == 2
    np.testing.assert_allclose(b[1], [2.2, 0, 4.2, 2])


def test_nms_empty_and_zero_area():
    b, k, s = weighted_nms(np.zeros((0, 4)), np.zeros((0, 7, 2)), np.zeros(0))
    assert b.shape == (0, 4) and k.shape == (0, 7, 2) and s.shape == (0,)
    # A zero-area best box is kept as is and stops the loop (as MediaPipe).
    b, _, s = weighted_nms(*palms(([1, 1, 1, 1], 0.9), ([0, 0, 2, 2], 0.5)))
    np.testing.assert_allclose(b, [[1, 1, 1, 1]])


@pytest.mark.parametrize("shift, n_out", [(1.05, 1), (1.1, 2)])  # IoU 0.311 / 0.290
def test_nms_threshold_is_iou_above_0_3(shift, n_out):
    _, _, s = weighted_nms(*palms(([0, 0, 2, 2], 0.9), ([shift, 0, shift + 2, 2], 0.8)))
    assert len(s) == n_out


@pytest.mark.parametrize("angle, expected", [(0, 0), (np.pi, -np.pi), (-np.pi, -np.pi),
                                             (3 * np.pi / 2, -np.pi / 2), (90, 90 - 28 * np.pi)])
def test_normalize_radians(angle, expected):
    assert normalize_radians(angle) == pytest.approx(expected)


@pytest.mark.parametrize("end, expected", [((0, -1), 0), ((1, 0), np.pi / 2),
                                           ((-1, 0), -np.pi / 2), ((0, 1), -np.pi)])
def test_rotation_to_upright(end, expected):
    # Wrist at the origin, middle finger MCP at end (image y points down).
    assert rotation(np.zeros(2), np.array(end, float), np.pi / 2) == pytest.approx(expected)


def test_mediapipe_target_angle_is_90_radians():
    # As MediaPipe runs it: an upright hand gets ~-26.6 deg, not 0.
    up = rotation(np.zeros(2), np.array([0, -1.0]), PALM_TARGET_ANGLE)
    assert np.degrees(up) == pytest.approx(np.degrees(90 - 28 * np.pi) - 90)


def test_transform_rect_upright():
    # Shift by 0.5 h toward the fingers (up), square on the long side, scale.
    r = transform_rect(RotatedRect(100, 100, 40, 20, 0), 2.6, -0.5)
    assert (r.cx, r.cy, r.w, r.h, r.rotation) == pytest.approx((100, 90, 104, 104, 0))


def test_transform_rect_shifts_along_the_rotated_axis():
    # Hand pointing right (rotation +90 deg): "up" in the crop is +x in the image.
    r = transform_rect(RotatedRect(100, 100, 40, 20, np.pi / 2), 2.6, -0.5)
    assert (r.cx, r.cy) == pytest.approx((110, 100))


def test_palm_roi_from_box_and_keypoints():
    box = np.array([80, 60, 120, 100.0])
    keypoints = np.zeros((7, 2))
    keypoints[0], keypoints[2] = (100, 100), (140, 100)  # pointing right
    r = palm_roi(box, keypoints, target=np.pi / 2)
    assert (r.cx, r.cy, r.w, r.rotation) == pytest.approx((120, 80, 104, np.pi / 2))


def test_crop_border_replicate_extends_edge_pixels():
    img = np.full((4, 4, 3), 200, np.uint8)
    out = crop(img, RotatedRect(2, 2, 8, 8), 8, cv2.BORDER_REPLICATE)
    np.testing.assert_allclose(out, 200 / 255, atol=1e-6)  # no black padding


class FakeLandmarkModel:
    """Returns fixed raw outputs: landmarks in 224 crop pixels, presence, P(right)."""

    def __init__(self, raw):
        self.raw, self.inputs = np.asarray(raw, np.float32).reshape(1, 63), []

    def run(self, _, feed):
        self.inputs.append(feed["input_1"])
        return [self.raw, np.float32([[0.9]]), np.float32([[0.2]]), np.zeros((1, 63), np.float32)]


def test_hand_landmarks_projects_to_the_image():
    raw = np.zeros((21, 3))
    raw[0] = (112, 112, 8.96)  # crop center; z = 0.1 * 224 * 0.4
    raw[1] = (112, 0, 0)       # top center of the crop
    model = FakeLandmarkModel(raw)
    roi = RotatedRect(300, 200, 100, 100, np.pi / 2)  # hand pointing right
    points, presence, right = hand_landmarks(model, np.zeros((480, 640, 3), np.uint8), roi)
    np.testing.assert_allclose(points[0], [300, 200, 10], atol=1e-4)  # z = 0.1 * roi width
    np.testing.assert_allclose(points[1], [350, 200, 0], atol=1e-4)   # "up" = +x here
    assert (presence, right) == pytest.approx((0.9, 0.2))
    assert model.inputs[0].shape == (1, 224, 224, 3)


def test_hand_landmarks_crop_replicates_the_image_edge():
    model = FakeLandmarkModel(np.zeros(63))
    img = np.full((480, 640, 3), 200, np.uint8)
    hand_landmarks(model, img, RotatedRect(10, 10, 100, 100, 0.3))  # ROI past the corner
    np.testing.assert_allclose(model.inputs[0], 200 / 255, atol=1e-6)


class FakeDetector:
    """Palm detector outputs with one palm per (anchor, logit, raw keypoint 2 offset)."""

    def __init__(self, *palms):
        self.boxes = np.zeros((1, 2016, 18), np.float32)
        self.scores = np.full((1, 2016, 1), -50, np.float32)
        for i, logit, kp2 in palms:
            self.boxes[0, i, 2:4] = 38.4                 # 0.2 x 0.2 of the input
            self.boxes[0, i, 8:10] = kp2                 # keypoint 2 (middle finger MCP)
            self.scores[0, i] = logit

    def run(self, _, feed):
        self.input = feed["input_1"]
        return [self.boxes, self.scores]


def test_pipeline_palm_roi_in_image_pixels():
    anchors = ssd_anchors()
    detector = FakeDetector((1500, 3.0, (19.2, 0)))
    img = image(640, 480)
    (roi,) = HandPipeline(detector, None, target_angle=np.pi / 2).palm_rois(img)
    np.testing.assert_array_equal(detector.input[0], crop(img, letterbox(640, 480), 192))
    # Letterbox 640x480 -> 640x640 square from y = -80; the palm points right.
    cx, cy = anchors[1500] * 640 - [0, 80]
    box = np.array([cx - 64, cy - 64, cx + 64, cy + 64])
    keypoints = np.tile([cx, cy], (7, 1))
    keypoints[2] += (64, 0)
    expected = palm_roi(box, keypoints, np.pi / 2)
    assert (roi.cx, roi.cy, roi.w, roi.rotation) == pytest.approx(
        (expected.cx, expected.cy, expected.w, np.pi / 2))


def test_pipeline_keeps_the_best_num_hands_palms():
    up = (0, -19.2)  # palms pointing up: rotation 0, the ROI only shifts in y
    detector = FakeDetector((100, 1.0, up), (1200, 3.0, up), (1900, 2.0, up))  # far apart
    rois = HandPipeline(detector, None, target_angle=np.pi / 2).palm_rois(
        np.zeros((480, 640, 3), np.uint8))
    anchors = ssd_anchors()
    assert len(rois) == 2
    assert [r.cx for r in rois] == pytest.approx([anchors[1200, 0] * 640, anchors[1900, 0] * 640])


class FakePresenceModel(FakeLandmarkModel):
    def __init__(self, presences):
        super().__init__(np.zeros(63))
        self.presences = iter(presences)

    def run(self, _, feed):
        out = super().run(_, feed)
        out[1] = np.float32([[next(self.presences)]])
        return out


def test_pipeline_drops_hands_at_or_below_min_presence():
    detector = FakeDetector((100, 3.0, 0), (1900, 2.0, 0))
    pipe = HandPipeline(detector, FakePresenceModel([0.5, 0.51]))
    hands = pipe(np.zeros((480, 640, 3), np.uint8))
    assert [h[1] for h in hands] == pytest.approx([0.51])  # presence must be > 0.5


def hand_points(x0=100.0, y0=100.0):
    """(21, 3) landmarks on a 5-wide grid, 20 px apart; baseline 72.1 px (0, 5, 17)."""
    i = np.arange(21)
    return np.stack([x0 + (i % 5) * 20, y0 + (i // 5) * 20, np.zeros(21)], axis=1)


def test_baseline_is_the_longest_palm_side():
    p = hand_points()
    p[0, :2], p[5, :2], p[17, :2] = (0, 0), (30, 0), (0, 40)  # sides 30, 50, 40
    assert baseline(p) == pytest.approx(50)


MOVABLE = [i for i in range(21) if i not in (0, 5, 17)]  # leaves the baseline as is


def moved(points, n, by=50.0):
    """Copy with n landmarks (not the baseline ones) moved down by `by` pixels."""
    out = points.copy()
    out[MOVABLE[:n], 1] += by
    return out


def test_same_hand_needs_10_close_landmarks():
    a = hand_points()  # baseline 72.1: landmarks match within 14.4 px
    assert same_hand(a, moved(a, 11))      # 10 still match
    assert not same_hand(a, moved(a, 12))  # 9 match


def test_same_hand_needs_overlapping_bounds():
    a = hand_points()
    assert same_hand(a, a)
    assert not same_hand(a, moved(a, 11, by=2000))  # 10 match, bounds IoU < 0.2


def test_deduplicate_keeps_the_first_of_each_hand():
    left, right = hand_points(100), hand_points(400)
    hands = [(left, 0.9), (right, 0.8), (left + 1, 0.7)]
    assert [h[1] for h in deduplicate(hands)] == [0.9, 0.8]


def test_same_hand_uses_the_larger_baseline():
    a = hand_points()
    b = moved(a, 12, by=30)       # 30 px: too far for a's 14.4 px threshold
    b[17, :2] = (100, 350)        # but b's baseline is 250: threshold 50
    assert baseline(b) == pytest.approx(250)
    assert same_hand(a, b)


def test_pipeline_deduplicates_hands(monkeypatch):
    monkeypatch.setattr(hands_onnx, "deduplicate", lambda hands: hands[:1])
    detector = FakeDetector((100, 3.0, 0), (1900, 2.0, 0))
    hands = HandPipeline(detector, FakePresenceModel([0.9, 0.8]))(np.zeros((480, 640, 3), np.uint8))
    assert [h[1] for h in hands] == pytest.approx([0.9])

def tracking_pipeline(tracked, palms):
    """A pipeline whose palm detector finds palms and whose landmark model
    returns each ROI's center as a hand; it tracks tracked."""
    pipe = HandPipeline(None, None)
    pipe.palm_rois = lambda image: list(palms)
    pipe.landmarks = lambda image, rois: [(np.full((21, 3), [r.cx, r.cy, 0]), 1.0, 1.0)
                                          for r in rois]
    pipe.tracked = list(tracked)
    return pipe


def centers(hands):
    return [h[0][0, 0] for h in hands]


def test_track_keeps_a_palm_touching_the_tracked_hand():
    # The other hand's ROI overlaps the tracked one by IoU 0.67 (> min_tracking).
    hand, other = RotatedRect(100, 100, 100, 100), RotatedRect(120, 100, 100, 100)
    hands = tracking_pipeline([hand], [hand, other]).track(None)
    assert centers(hands) == [100, 120]


def test_track_keeps_a_tracked_hand_the_detector_misses():
    hand, far = RotatedRect(100, 100, 100, 100), RotatedRect(400, 100, 100, 100)
    hands = tracking_pipeline([hand], [far]).track(None)
    assert centers(hands) == [400, 100]
