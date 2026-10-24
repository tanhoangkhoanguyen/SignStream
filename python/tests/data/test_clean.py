"""Tests for clean: frame filter by required hands, reviewed frames."""

import numpy as np
import pytest

from signstream.data.clean import EXPORTED, REQUIRED_SLOTS, image_path, keep_frames, reviewed_frames
from signstream.data.labels import LABELS

# One frame per hand combination: (slot 0 = right, slot 1 = left) present.
COMBOS = [(0, 0), (1, 0), (0, 1), (1, 1)]


def take(combos=COMBOS):
    frames = np.zeros((len(combos), 2, 21, 4), np.float32)
    for t, present in enumerate(combos):
        for slot, p in enumerate(present):
            frames[t, slot, :, :3] = 7  # non-zero points must not count as presence
            frames[t, slot, :, 3] = p
    return frames


@pytest.mark.parametrize("label, kept", [
    ("unlimited_void", [False, True, False, True]),  # right hand, left optional
    ("nue", [False, False, False, True]),            # both hands
    ("idle", [True, True, True, True]),              # everything, even no hands
])
def test_keep_frames(label, kept):
    np.testing.assert_array_equal(keep_frames(take(), label), kept)


def test_every_label_has_a_rule_and_other_signs_need_both_hands():
    assert REQUIRED_SLOTS.keys() == set(LABELS)
    for label in set(LABELS) - {"unlimited_void", "idle"}:
        assert REQUIRED_SLOTS[label] == [0, 1]


def test_empty_take():
    assert keep_frames(take([]), "nue").shape == (0,)


def test_reviewed_frames_not_exported_yet(tmp_path):
    assert reviewed_frames(tmp_path) == {}


def test_reviewed_frames_lists_remaining_images_of_exported_takes(tmp_path):
    for take_id, frames in [("self/nue/s1_000", [0, 2, 10]), ("self/nue/s1_001", [0]),
                            ("self/idle/s1_000", [3])]:
        for i in frames:
            image_path(tmp_path, take_id, i).parent.mkdir(parents=True, exist_ok=True)
            image_path(tmp_path, take_id, i).touch()
    image_path(tmp_path, "self/nue/s1_001", 0).unlink()  # every image deleted
    (tmp_path / EXPORTED).write_text("self/nue/s1_000\nself/nue/s1_001\n", encoding="utf-8")
    kept = reviewed_frames(tmp_path)
    assert kept.keys() == {"self/nue/s1_000", "self/nue/s1_001"}  # idle not exported
    assert sorted(kept["self/nue/s1_000"]) == [0, 2, 10]
    assert kept["self/nue/s1_001"] == []  # all frames dropped, not "not reviewed"
