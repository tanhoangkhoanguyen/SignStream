"""Tests for features: per-hand box normalization and the wrist vector."""

from pathlib import Path

import numpy as np
import pytest

from signstream.etl.features import N_FEATURES, hand_boxes, normalize, normalize_hands, wrist_vector

RNG = np.random.default_rng(0)


def hand(x0, y0, w, h, z=10.0):
    """21 random points spanning exactly [x0, x0+w] x [y0, y0+h], presence 1."""
    pts = np.empty((21, 4), np.float32)
    pts[:, 0] = x0 + RNG.random(21) * w
    pts[:, 1] = y0 + RNG.random(21) * h
    pts[[0, 1], 0] = x0, x0 + w
    pts[[0, 1], 1] = y0, y0 + h
    pts[:, 2] = RNG.normal(0, z, 21)
    pts[:, 3] = 1
    return pts


def frames(*pairs):
    """(T, 2, 21, 4) from (slot0, slot1) pairs; None = missing hand."""
    out = np.zeros((len(pairs), 2, 21, 4), np.float32)
    for t, pair in enumerate(pairs):
        for s, h in enumerate(pair):
            if h is not None:
                out[t, s] = h
    return out


def norm(f):
    return normalize_hands(f, hand_boxes(f))


def test_box_is_square_centered_with_margin():
    corner, side, valid = hand_boxes(frames((hand(100, 200, 100, 50), None)))
    assert side[0, 0] == pytest.approx(120)
    assert corner[0, 0] == pytest.approx([150 - 60, 225 - 60])
    assert valid.tolist() == [[True, False]]


@pytest.mark.parametrize("w, h, long_axis", [(100, 50, 0), (50, 100, 1)])
def test_longer_side_spans_middle_of_unit_box(w, h, long_axis):
    out = norm(frames((hand(100, 200, w, h), None)))[0, 0]
    lo, hi = out[:, :2].min(axis=0), out[:, :2].max(axis=0)
    assert lo[long_axis] == pytest.approx(1 / 12) and hi[long_axis] == pytest.approx(11 / 12)
    # Shorter side keeps its proportion (no stretching): half as long, centered.
    short = 1 - long_axis
    assert hi[short] - lo[short] == pytest.approx(5 / 12)
    assert (lo[short] + hi[short]) / 2 == pytest.approx(0.5)


def test_translation_invariant():
    f = frames((hand(100, 200, 80, 60), hand(300, 100, 50, 90)))
    moved = f.copy()
    moved[..., :2] += [[[[123.5, -40.25]]]]
    np.testing.assert_allclose(norm(moved), norm(f), atol=1e-5)


def test_scale_invariant():
    # Closer to the camera: x, y and z all grow by the same factor.
    f = frames((hand(100, 200, 80, 60), hand(300, 100, 50, 90)))
    big = f.copy()
    big[..., :3] *= 2.5
    np.testing.assert_allclose(norm(big), norm(f), atol=1e-5)


def test_hands_are_independent():
    # Moving one hand must not change the other's shape.
    a, b = hand(100, 200, 80, 60), hand(300, 100, 50, 90)
    out = norm(frames((a, b), (a, hand(10, 10, 30, 30)), (a, None)))
    np.testing.assert_array_equal(out[1, 0], out[0, 0])
    np.testing.assert_array_equal(out[2, 0], out[0, 0])


def test_missing_and_tiny_hands_are_zeros():
    tiny = hand(50, 50, 0.5, 0.5)  # box 0.6 px < 1 px
    out = norm(frames((None, hand(10, 10, 40, 40)), (tiny, None), (None, None)))
    assert not out[0, 0].any() and not out[1].any() and not out[2].any()
    assert (out[0, 1, :, 3] == 1).all()


def test_keeps_shape_and_dtype():
    f = frames((hand(0, 0, 10, 10), None))
    out = norm(f)
    assert out.shape == f.shape and out.dtype == np.float32


# --- wrist vector / normalize ----------------------------------------------


def pair(dx_px, dy_px, side=80):
    """Two square hands with box side `side`; wrist 1 = wrist 0 + (dx_px, dy_px)."""
    w = side / 1.2
    return hand(100, 100, w, w), hand(100 + dx_px, 100 + dy_px, w, w)


def wrists(f):
    return wrist_vector(f, hand_boxes(f))


def test_wrist_vector_matches_format_example():
    # FORMAT.md: wrists 100 px apart horizontally, both boxes 80 px -> dx = 1.25.
    np.testing.assert_allclose(wrists(frames(pair(100, 0))), [[1.25, 0]], atol=1e-5)


def test_wrist_vector_uses_mean_box_side():
    a = hand(100, 100, 100 / 1.2, 100 / 1.2)  # box 100
    b = hand(200, 160, 50 / 1.2, 50 / 1.2)  # box 50
    np.testing.assert_allclose(wrists(frames((a, b))), [[100 / 75, 60 / 75]], atol=1e-5)


def test_wrist_vector_is_slot_1_minus_slot_0():
    a, b = pair(100, -30)
    np.testing.assert_allclose(wrists(frames((b, a))), -wrists(frames((a, b))), atol=1e-5)


def test_wrist_vector_zero_unless_both_hands_valid():
    a, b = pair(100, 0)
    tiny = hand(300, 300, 0.5, 0.5)
    assert not wrists(frames((a, None), (None, b), (a, tiny))).any()


def test_normalize_layout():
    f = frames(pair(100, 20), (hand(0, 0, 30, 40), None))
    out = normalize(f)
    assert out.shape == (2, N_FEATURES) == (2, 170) and out.dtype == np.float32
    np.testing.assert_array_equal(out[:, :168], norm(f).reshape(2, -1))
    np.testing.assert_array_equal(out[:, 168:], wrists(f))


def test_normalize_invariant_to_position_and_distance():
    # Same pose elsewhere in the frame, closer to the camera.
    f = frames(pair(100, 20), pair(-60, 45, side=120))
    moved = f.copy()
    moved[..., :3] *= 1.7
    moved[..., :2] += [[[[-80.0, 35.0]]]]
    np.testing.assert_allclose(normalize(moved), normalize(f), atol=1e-5)


# --- golden files (C++ parity) ---------------------------------------------

GOLDEN = Path(__file__).resolve().parents[1] / "golden"


def test_matches_golden():
    # C++ normalize must reproduce the same files.
    x = np.load(GOLDEN / "normalize_in.npy")
    np.testing.assert_allclose(normalize(x), np.load(GOLDEN / "normalize_out.npy"), atol=1e-6)


def test_golden_covers_missing_hands():
    present = (np.load(GOLDEN / "normalize_in.npy")[:, :, 0, 3] > 0).tolist()
    for case in ([True, True], [True, False], [False, True], [False, False]):
        assert case in present
