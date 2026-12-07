"""Tests for bench.run_all: results rows."""

import csv

from signstream.bench.run_all import CPP, PYTHON, append_rows, speed_rows


def test_speed_rows_median_per_flow_and_every_run():
    rows = speed_rows({CPP: [700.4, 1025.0, 569.0], PYTHON: [2798.0], "none": []}, 150, 90000, "2026-12-07")
    assert [r["config"] for r in rows] == [CPP, PYTHON]  # a flow without runs gets no row
    assert rows[0] == {"issue": 38, "date": "2026-12-07", "config": CPP, "takes": 150, "frames": 90000,
                       "runs": 3, "wall_s": "700.40", "setup": "run_all; runs 700 / 1025 / 569 s"}
    assert (rows[1]["runs"], rows[1]["wall_s"]) == (1, "2798.00")


def test_append_rows_keeps_the_header_and_leaves_missing_columns_empty(tmp_path):
    path = tmp_path / "results.csv"
    path.write_text("issue,config,wall_s,setup\n31,old,1.00,x\n", encoding="utf-8")
    append_rows(path, [{"issue": 38, "config": "new", "setup": "y"}])
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert rows == [["issue", "config", "wall_s", "setup"], ["31", "old", "1.00", "x"], ["38", "new", "", "y"]]
