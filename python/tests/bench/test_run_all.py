"""Tests for bench.run_all: results rows."""

import csv

from signstream.bench.run_all import (CPP, PYTHON, append_rows, first_take_per_label, parse_profile,
                                      speed_rows, stage_row)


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


def test_first_take_per_label_in_manifest_order(tmp_path):
    manifest, sample = tmp_path / "manifest.csv", tmp_path / "sample.csv"
    manifest.write_text("take_id,label\nnue/3,nue\nnue/1,nue\nidle/2,idle\nidle/0,idle\n", encoding="utf-8")
    first_take_per_label(manifest, sample)
    assert sample.read_text(encoding="utf-8").splitlines() == ["take_id,label", "nue/3,nue", "idle/2,idle"]


def test_parse_profile_reads_the_table_after_its_header():
    stdout = "[1/2] a\nstage      seconds  share  ms/frame\ndecode    1.00  2.0%  0.150\nlandmark  9.00 98.0%  58.910\n\n"
    assert parse_profile(stdout) == {"decode": 0.15, "landmark": 58.91}


def test_stage_row_fills_known_stage_columns_and_lists_every_stage():
    row = stage_row(PYTHON, {"decode": 1.0, "hand models": 3.0}, 52.346, 13, 7800, "2026-12-07")
    assert {k: v for k, v in row.items() if k.endswith("_ms_per_frame")} == {"decode_ms_per_frame": "1.00"}
    assert (row["issue"], row["wall_s"], row["frames"]) == (44, "52.35", 7800)
    assert row["setup"] == "run_all; first take of each label; decode 1.00 ms/frame 25.0%, hand models 3.00 ms/frame 75.0%"
