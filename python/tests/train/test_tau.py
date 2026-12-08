"""Tests for tuning tau on spliced takes."""

import numpy as np
import pytest

from signstream.data.labels import LABELS
from signstream.train.activation import IDLE
from signstream.train.tau import GAP_FRAMES, SIGN_FRAMES, choose, evaluate, splice

NUE, YUTA = LABELS.index("nue"), LABELS.index("yuta")
FRAME = LABELS.index("uro")  # a column for frame numbers in the splice test


def take(label: int, n: int = 300, said: int | None = None) -> tuple[int, np.ndarray]:
    """A take of label whose frames all say `said` (default: the label) for sure."""
    p = np.zeros((n, len(LABELS)), np.float32)
    p[:, label if said is None else said] = 1
    return label, p


def test_splice_alternates_idle_gaps_and_every_sign_once():
    idle = np.zeros((300, len(LABELS)), np.float32)
    idle[:, IDLE] = np.arange(300)  # frame number, to see which frames were cut
    nue = take(NUE)
    nue[1][:, FRAME] = np.arange(300)
    takes = [nue, take(YUTA), (IDLE, idle)]
    streams = splice(takes, 20, seed=1)
    assert len(streams) == 20 and {tuple(t) for _, t, _ in streams} == {(NUE, YUTA), (YUTA, NUE)}
    for p, truth, spans in streams:
        assert [label for _, _, label in spans] == truth
        ends = [0] + [x for s in spans for x in s[:2]] + [len(p)]
        for (a, b), (low, high) in zip(zip(ends[::2], ends[1::2]), [GAP_FRAMES] * 3):
            assert low <= b - a <= high and np.all(np.diff(p[a:b, IDLE]) == 1)  # one cut of an idle take
        for a, b, label in spans:
            assert SIGN_FRAMES[0] <= b - a <= SIGN_FRAMES[1] and np.all(p[a:b, label] == 1)
        a, b, _ = spans[truth.index(NUE)]
        assert np.all(np.diff(p[a:b, FRAME]) == 1)  # one cut of the nue take
    # Cuts start anywhere in their take.
    assert len({p[0, IDLE] for p, _, _ in streams}) > 1
    assert len({p[s[truth.index(NUE)][0], FRAME] for p, truth, s in streams}) > 1
    assert [t for _, t, _ in splice(takes, 20, seed=1)] == [t for _, t, _ in streams]


def test_evaluate_sure_takes():
    takes = [take(NUE), take(YUTA), take(IDLE)]
    r = evaluate(takes, splice(takes, 10), 0.8)
    # The window holds idle frames (no sign) first: the 9th sign frame beats 0.8 x 10.
    assert r["levenshtein"] == 1 and (r["fired"], r["missed"], r["wrong"], r["extra"]) == (20, 0, 0, 0)
    assert r["reaction_p50_s"] == r["reaction_p95_s"] == pytest.approx(8 / 30)
    assert (r["idle_fires"], r["idle_minutes"]) == (0, pytest.approx(300 / 30 / 60))
    assert (r["whole_takes"], r["sign_takes"]) == (2, 2)


def test_evaluate_counts_wrong_and_missed_signs_and_idle_fires():
    nue_as_yuta, yuta_weak = take(NUE, said=YUTA), take(YUTA)
    yuta_weak[1][:, YUTA] = 0.5  # never beats tau 0.8
    idle_as_nue = take(IDLE, said=NUE)
    takes = [nue_as_yuta, yuta_weak, take(IDLE)]
    r = evaluate(takes, splice(takes, 4), 0.8)
    assert (r["fired"], r["missed"], r["wrong"]) == (0, 4, 4) and r["levenshtein"] == 0.5
    assert r["whole_takes"] == 0
    takes = [take(YUTA), idle_as_nue]  # gaps fire nue: extra; the whole idle take fires once
    r = evaluate(takes, splice(takes, 4), 0.8)
    assert (r["fired"], r["extra"], r["idle_fires"]) == (4, 4, 1)


def test_choose_the_best_then_the_lowest_tau():
    assert choose({0.5: {"levenshtein": 0.7}, 0.8: {"levenshtein": 0.86}, 0.9: {"levenshtein": 0.86}}) == 0.8
    assert choose({0.5: {"levenshtein": 0.9}, 0.8: {"levenshtein": 0.86}}) == 0.5
