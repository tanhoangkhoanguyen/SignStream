"""Tests for the C++ vs Python parity comparison."""

import numpy as np
import pytest

from signstream.etl.parity import compare, summarize


def take(T=4, seed=0):
    """(T, 2, 21, 4): both hands present, slot 0 left of slot 1."""
    f = np.zeros((T, 2, 21, 4), np.float32)
    f[..., :2] = np.random.default_rng(seed).random((T, 2, 21, 2)) * 50
    f[:, 1, :, 0] += 300
    f[..., 3] = 1
    return f


def test_compare():
    py, cpp = take(), take()
    cpp[..., 2] += 7  # z is not part of the error
    cpp[0, 0, :, :2] += (3, 4)  # frame 0, slot 0: 5 px off
    cpp[1] = cpp[1, ::-1]  # frame 1: hands in opposite slots
    cpp[2, 1] = 0  # frame 2: C++ misses slot 1
    py[3, 1] = cpp[3, 1] = 0  # frame 3: both miss slot 1
    r = compare(py, cpp)
    assert (r["slots"], r["agree"], r["two_hand"], r["swapped"]) == (8, 7, 2, 1)
    assert len(r["error"]) == 6 and r["error"][0] == pytest.approx(5)
    assert r["error"][[1, 4, 5]] == pytest.approx(0)  # untouched hands


def test_compare_refuses_different_frame_counts():
    with pytest.raises(ValueError, match=r"Python 4, C\+\+ 3"):
        compare(take(4), take(3))


def test_summarize_pools_takes():
    r = lambda agree, err, two, swapped: {"slots": 10, "agree": agree, "error": np.array(err),
                                          "two_hand": two, "swapped": swapped}
    s = summarize([r(10, [1.0, 2.0], 3, 2), r(8, [3.0], 4, 1)])
    assert (s["takes"], s["agree"], s["two_hand"], s["swapped"]) == (2, 0.9, 7, 3)
    assert s["mean"] == 2 and s["p95"] == pytest.approx(2.9)
