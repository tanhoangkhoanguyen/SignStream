"""Tests for extract: hand slots, pixel conversion, video extraction."""

import csv
import itertools
from types import SimpleNamespace as NS

import cv2
import numpy as np
import pytest

from signstream.etl import extract
from signstream.etl.extract import assign_slots, extract_all, extract_take, to_frame
from signstream.etl.shards import LandmarkStore
from signstream.hands.get_models import HAND_LANDMARKER
from signstream.paths import ROOT

RAW = ROOT / "data" / "raw"
needs_model = pytest.mark.skipif(not HAND_LANDMARKER.is_file(),
                                 reason="run signstream.hands.get_models (README)")


def hand(wrist_x, rest_x=None, seed=0):
    """(21, 3) pixels; wrist at wrist_x, other points around rest_x."""
    pts = np.random.default_rng(seed).random((21, 3), dtype=np.float32) * 50
    pts[1:, 0] += wrist_x if rest_x is None else rest_x
    pts[0, 0] = wrist_x
    return pts


def check(frame, slot0, slot1):
    assert frame.shape == (2, 21, 4) and frame.dtype == np.float32
    for slot, pts in ((0, slot0), (1, slot1)):
        if pts is None:
            assert not frame[slot].any()
        else:
            np.testing.assert_array_equal(frame[slot, :, :3], pts)
            assert (frame[slot, :, 3] == 1).all()


def test_no_hands_is_all_zeros():
    check(assign_slots(np.zeros((0, 21, 3), np.float32), []), None, None)


@pytest.mark.parametrize("labels", [["Right", "Left"], ["Left", "Right"], ["Left", "Left"]])
def test_two_hands_by_wrist_x_whatever_the_labels(labels):
    # On raw frames the person's right hand is on the left of the image.
    right, left = hand(100, seed=1), hand(400, seed=2)
    check(assign_slots(np.stack([right, left]), labels), right, left)
    check(assign_slots(np.stack([left, right]), labels), right, left)


def test_two_hands_use_wrist_not_hand_center():
    # Crossed: wrist further left, fingers further right than the other hand.
    a, b = hand(100, rest_x=500, seed=1), hand(200, rest_x=150, seed=2)
    check(assign_slots(np.stack([b, a]), ["Right", "Left"]), a, b)


def test_two_hands_tie_keeps_detection_order():
    a, b = hand(100, seed=1), hand(100, seed=2)
    check(assign_slots(np.stack([a, b]), ["Left", "Right"]), a, b)


@pytest.mark.parametrize("label, slot", [("Right", 0), ("Left", 1)])
def test_one_hand_by_handedness(label, slot):
    h = hand(300)
    expected = (h, None) if slot == 0 else (None, h)
    check(assign_slots(h[None], [label]), *expected)


def test_more_than_two_hands_raises():
    with pytest.raises(ValueError, match="at most 2"):
        assign_slots(np.stack([hand(1), hand(2), hand(3)]), ["Left"] * 3)


def test_to_frame_scales_to_pixels_z_like_x():
    lm = NS(x=0.5, y=0.25, z=0.1)
    result = NS(hand_landmarks=[[lm] * 21], handedness=[[NS(category_name="Left")]])
    frame = to_frame(result, (480, 640, 3))
    np.testing.assert_allclose(frame[1, :, :3], np.tile([320, 120, 64], (21, 1)), rtol=1e-6)
    assert not frame[0].any() and (frame[1, :, 3] == 1).all()


def test_to_frame_no_hands():
    assert not to_frame(NS(hand_landmarks=[], handedness=[]), (480, 640, 3)).any()


def blank_video(path, frames=5):
    """Small HFYU video with no hands."""
    path.parent.mkdir(parents=True, exist_ok=True)
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"HFYU"), 30, (160, 120))
    for i in range(frames):
        out.write(np.full((120, 160, 3), i * 50 % 256, np.uint8))
    out.release()
    return path


@needs_model
def test_no_hand_video_gives_empty_frames(tmp_path):
    frames = extract_take(blank_video(tmp_path / "blank.mkv"))
    assert frames.shape == (5, 2, 21, 4) and frames.dtype == np.float32
    assert not frames.any()


@needs_model
def test_step_times_add_up(tmp_path, monkeypatch):
    monkeypatch.setattr(extract, "time", NS(perf_counter=itertools.count().__next__))  # 1 s per read
    times = {"decode": 100}
    extract_take(blank_video(tmp_path / "blank.mkv"), times=times)
    assert times == {"decode": 105, "convert": 5, "hand models": 5, "to frame": 5}  # 5 frames


def test_unreadable_video_raises(tmp_path):
    with pytest.raises(OSError, match="cannot read"):
        extract_take(tmp_path / "missing.mkv")


@needs_model
@pytest.mark.parametrize("take", sorted(RAW.rglob("*.mkv"))[:3] or
                         [pytest.param(None, marks=pytest.mark.skip("no takes in data/raw"))])
def test_real_take(take):
    frames = extract_take(take)
    presence = frames[..., 3]
    assert len(frames) > 0 and presence.any()  # a take shows a sign
    assert np.isin(presence, (0, 1)).all()
    assert (presence.min(axis=2) == presence.max(axis=2)).all()  # per hand
    assert not frames[presence == 0].any()  # missing hand is all zeros


@needs_model
def test_extract_all_writes_every_manifest_take(tmp_path):
    lengths = {"self/nue/000": 3, "self/nue/001": 5, "self/idle/000": 2}
    for take_id, n in lengths.items():
        blank_video(tmp_path / "data/raw" / f"{take_id}.mkv", n)
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["take_id", "path"])
        w.writerows([t, f"data/raw/{t}.mkv"] for t in lengths)
    times = {}
    assert extract_all(manifest, tmp_path, tmp_path / "landmarks", times) == 3
    assert set(times) == {"decode", "convert", "hand models", "to frame", "write"}
    store = LandmarkStore(tmp_path / "landmarks")
    assert list(store.index) == list(lengths)  # all takes, manifest order
    for take_id, n in lengths.items():
        assert store.load_take(take_id).shape == (n, 2, 21, 4)
