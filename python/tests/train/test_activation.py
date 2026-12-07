"""Tests for the offline activation: the same cases as tests/pipeline/activation_test.cpp."""

import numpy as np

from signstream.data.labels import LABELS
from signstream.train.activation import IDLE, activate, levenshtein

A, B = 0, 1


def probs(*frames: dict) -> np.ndarray:
    out = np.zeros((len(frames), len(LABELS)), np.float32)
    for f, classes in enumerate(frames):
        for c, v in classes.items():
            out[f, c] = v
    return out


I, SURE_A, SURE_B = {IDLE: 1}, {A: 1}, {B: 1}


def test_fires_when_the_window_margin_beats_tau():
    # Window 2: margins 0.2, 0.4, then 0.6 > 0.5 once the weak frame left the window.
    weak, strong = {A: 0.6, B: 0.4}, {A: 0.8, B: 0.2}
    assert activate(probs(weak, strong, strong, strong, strong), 0.5, window=2) == [(2, A)]


def test_another_sign_fires_at_once():
    p = probs(SURE_A, SURE_A, SURE_B, SURE_B, SURE_B, SURE_A, SURE_A)
    assert activate(p, 0.5, window=2) == [(0, A), (3, B), (6, A)]


def test_the_same_sign_again_only_after_idle_frames():
    # Idle runs of 2 and 1 frames are not 3 in a row; after 3, A again.
    p = probs(SURE_A, I, I, SURE_A, SURE_A, I, SURE_A, SURE_A, I, I, I, SURE_A)
    assert activate(p, 0.4, window=2, rearm=3) == [(0, A), (11, A)]


def test_idle_is_not_in_the_margin():
    assert activate(probs({A: 0.45, IDLE: 0.4, B: 0.15}), 0.25) == [(0, A)]


def test_levenshtein():
    assert levenshtein([], [1, 2]) == 2 and levenshtein([1, 2], []) == 2
    assert levenshtein([1, 2, 3], [1, 2, 3]) == 0
    assert levenshtein([1, 9, 3], [1, 2, 3]) == 1  # substitution
    assert levenshtein([1, 2, 2, 3], [1, 2, 3]) == 1  # deletion
    assert levenshtein([1, 3], [1, 2, 3]) == 1  # insertion
    assert levenshtein([2, 1], [1, 2]) == 2
