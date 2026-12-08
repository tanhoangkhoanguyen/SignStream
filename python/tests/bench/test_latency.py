"""Tests for bench.latency: stage spans and percentiles of a realtime log."""

import numpy as np
import pytest

from signstream.bench.latency import WARMUP_FRAMES, percentiles, stage_percentiles, stage_spans


def write_log(path, rows):
    lines = ["frame,captured_ms,features_ms,displayed_ms"]
    lines += [f"{i},{c},{f},{d}" for i, (c, f, d) in enumerate(rows)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_stages_skip_warmup_and_take_percentiles(tmp_path):
    # Warm-up frames are slow and must not count; then features takes 10..109 ms
    # and display 2 ms, so end to end is features + 2.
    rows = [(33 * i, 33 * i + 500, 33 * i + 600) for i in range(WARMUP_FRAMES)]
    t0 = 33 * WARMUP_FRAMES
    rows += [(t0 + 33 * i, t0 + 33 * i + 10 + i, t0 + 33 * i + 12 + i) for i in range(100)]
    write_log(tmp_path / "log.csv", rows)
    stats = stage_percentiles(tmp_path / "log.csv")
    features = np.arange(10, 110)
    assert list(stats) == ["features", "displayed", "end_to_end"]
    assert stats["features"] == pytest.approx(tuple(np.percentile(features, [50, 99])))
    assert stats["displayed"] == pytest.approx((2, 2))
    assert stats["end_to_end"] == pytest.approx(tuple(np.percentile(features + 2, [50, 99])))


def test_log_shorter_than_warmup_is_an_error(tmp_path):
    write_log(tmp_path / "log.csv", [(0, 10, 12)] * WARMUP_FRAMES)
    with pytest.raises(ValueError, match="warm-up"):
        stage_percentiles(tmp_path / "log.csv")


def test_spans_of_several_logs_pool_into_one_percentile(tmp_path):
    warmup = [(0, 1, 2)] * WARMUP_FRAMES
    write_log(tmp_path / "a.csv", warmup + [(0, 10, 11), (0, 30, 31)])
    write_log(tmp_path / "b.csv", warmup + [(0, 20, 21)])
    (names, a), (_, b) = stage_spans(tmp_path / "a.csv"), stage_spans(tmp_path / "b.csv")
    stats = percentiles(names, np.concatenate([a, b]))
    assert stats["features"] == pytest.approx((20, np.percentile([10, 20, 30], 99)))
