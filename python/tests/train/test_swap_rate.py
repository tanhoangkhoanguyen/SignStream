"""Tests for the hand-slot swap report."""

import numpy as np

from signstream.train.swap_rate import swaps, wrong_hand


def take(centroids):
    """(T, 2, 2) hand positions (nan = hand missing) -> (T, 2, 21, 4) frames.

    Both wrists sit on one point, as in crossed hands: only the rest tells hands apart.
    """
    c = np.asarray(centroids, np.float32)
    frames = np.zeros((len(c), 2, 21, 4), np.float32)
    frames[..., :2] = c[:, :, None]
    frames[:, :, 0, :2] = 200
    frames[..., 3] = 1
    frames[np.isnan(c[..., 0])] = 0
    return frames


L, R, NO = (100, 200), (300, 200), (np.nan, np.nan)


def test_swaps_counts_traded_slots_over_two_hand_pairs():
    # pairs: two kept, one traded; the last two pairs have one hand only.
    assert swaps(take([[L, R], [L, R], [L, R], [R, L], [L, NO], [L, R]])) == (1, 3)


def test_wrong_hand_counts_one_hand_frames_in_slot_1():
    assert wrong_hand(take([[L, NO], [NO, R], [NO, R], [L, R], [NO, NO]])) == (2, 3)
