"""Tests for dataset: frame filter by required hands."""

import numpy as np
import pytest

from dataset import REQUIRED_SLOTS, keep_frames
from labels import LABELS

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
