"""Tests for viz: landmark drawing, review image export."""

import csv

import cv2
import numpy as np
import pytest
from mediapipe.tasks.python.vision import HandLandmarksConnections

from signstream.data.clean import EXPORTED, image_path
from signstream.etl.shards import ShardWriter
from signstream.viz import HAND_CONNECTIONS, SLOT_COLORS, draw_hands, export_all, export_take


def frame_with(slots):
    """(2, 21, 4) frame; the given slots hold a hand spread over a 5x5 grid."""
    frame = np.zeros((2, 21, 4), np.float32)
    grid = np.stack(np.meshgrid(np.arange(5), np.arange(5)), -1).reshape(-1, 2)[:21]
    for slot in slots:
        frame[slot, :, :2] = 20 + grid * 15 + slot * 100
        frame[slot, :, 3] = 1
    return frame


def colors(image):
    return {tuple(c) for c in image.reshape(-1, 3)}


def test_skeleton_matches_mediapipe():
    theirs = HandLandmarksConnections.HAND_CONNECTIONS
    assert sorted(map(sorted, HAND_CONNECTIONS)) == sorted(sorted((c.start, c.end)) for c in theirs)


def test_each_slot_drawn_at_its_points_in_its_color():
    image = np.zeros((240, 320, 3), np.uint8)
    frame = frame_with([0, 1])
    draw_hands(image, frame)
    for slot, color in enumerate(SLOT_COLORS):
        for x, y in frame[slot, :, :2].astype(int):
            assert tuple(image[y, x]) == color


def test_missing_hand_is_not_drawn():
    image = np.zeros((240, 320, 3), np.uint8)
    draw_hands(image, frame_with([1]))
    assert SLOT_COLORS[1] in colors(image) and SLOT_COLORS[0] not in colors(image)
    blank = np.zeros_like(image)
    draw_hands(blank, frame_with([]))
    assert not blank.any()


def video(path, n):
    """HFYU video whose frame i is filled with gray level 20 * i."""
    path.parent.mkdir(parents=True, exist_ok=True)
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"HFYU"), 30, (320, 240))
    for i in range(n):
        out.write(np.full((240, 320, 3), 20 * i, np.uint8))
    out.release()
    return path


def test_export_take_writes_kept_frames_annotated(tmp_path):
    frames = np.stack([frame_with([0])] * 4)
    export_take(video(tmp_path / "v.mkv", 4), frames, np.array([True, False, True, False]),
                tmp_path / "review", "self/nue/s1_000")
    written = sorted(p.relative_to(tmp_path / "review").as_posix()
                     for p in (tmp_path / "review").rglob("*.jpg"))
    assert written == ["self/nue/s1_000_00000.jpg", "self/nue/s1_000_00002.jpg"]
    image = cv2.imread(str(image_path(tmp_path / "review", "self/nue/s1_000", 2)))
    assert abs(int(image[230, 310, 0]) - 40) <= 3  # background of video frame 2 (JPEG)
    x, y = frames[2, 0, 0, :2].astype(int)
    np.testing.assert_allclose(image[y, x], SLOT_COLORS[0], atol=40)  # wrist drawn


def test_export_take_short_video_raises(tmp_path):
    with pytest.raises(OSError, match="frame 2 of 3"):
        export_take(video(tmp_path / "v.mkv", 2), np.stack([frame_with([0])] * 3),
                    np.ones(3, bool), tmp_path / "review", "t")


def test_export_all_skips_exported_takes_so_deletions_stay(tmp_path):
    ids = ["self/nue/s1_000", "self/nue/s1_001"]
    with ShardWriter(tmp_path / "landmarks") as w:
        for t in ids:
            w.add(t, np.stack([frame_with([0, 1])] * 2))
            video(tmp_path / f"{t}.mkv", 2)
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["take_id", "path", "label"], [ids[0], f"{ids[0]}.mkv", "nue"]])
    review = tmp_path / "review"
    args = (manifest, tmp_path, tmp_path / "landmarks", review)
    assert export_all(*args) == 1
    image_path(review, ids[0], 1).unlink()  # reviewer deletes a frame
    with manifest.open("a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([ids[1], f"{ids[1]}.mkv", "nue"])  # a new take
    assert export_all(*args) == 1
    assert not image_path(review, ids[0], 1).exists()
    assert image_path(review, ids[1], 1).exists()
    assert (review / EXPORTED).read_text(encoding="utf-8").split() == ids
