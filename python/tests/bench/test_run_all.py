"""Tests for bench.run_all: results rows."""

import csv

from pathlib import Path

from signstream.bench.run_all import (CPP, PYTHON, append_rows, first_per_label, median_round, parse_profile,
                                      parse_realtime, speed_rows, stage_row, write_manifest)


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


def test_first_per_label_in_row_order_written_as_a_manifest(tmp_path):
    rows = [{"take_id": t, "label": t.split("/")[0]} for t in ("nue/3", "nue/1", "idle/2", "idle/0")]
    write_manifest(tmp_path / "sample.csv", first_per_label(rows))
    assert (tmp_path / "sample.csv").read_text(encoding="utf-8").splitlines() == [
        "take_id,label", "nue/3,nue", "idle/2,idle"]


def test_parse_realtime_reads_the_log_path_and_frame_counts():
    stdout = "\n".join(["frames shown: 590, dropped: 10", "player ids: 1", "latency: C:/data/latency/x.csv",
                        "players: C:/data/latency/x-players.csv", ""])
    assert parse_realtime(stdout) == (Path("C:/data/latency/x.csv"), 590, 10)


def test_parse_profile_reads_the_table_after_its_header():
    stdout = "[1/2] a\nstage      seconds  share  ms/frame\ndecode    1.00  2.0%  0.150\nlandmark  9.00 98.0%  58.910\n\n"
    assert parse_profile(stdout) == {"decode": 0.15, "landmark": 58.91}


def test_stage_row_fills_known_stage_columns_and_lists_every_stage():
    row = stage_row(PYTHON, {"decode": 1.0, "hand models": 3.0}, 52.346, 13, 7800, "2026-12-07")
    assert {k: v for k, v in row.items() if k.endswith("_ms_per_frame")} == {"decode_ms_per_frame": "1.00"}
    assert (row["issue"], row["wall_s"], row["frames"]) == (44, "52.35", 7800)
    assert row["setup"] == "run_all; first take of each label; decode 1.00 ms/frame 25.0%, hand models 3.00 ms/frame 75.0%"


def test_median_round_takes_each_number_over_the_rounds():
    rounds = [{"shown": s, "dropped": 600 - s, "p50_p99_ms": {"features": (p50, p99), "displayed": (1, 2)}}
              for s, p50, p99 in ((590, 20, 30), (100, 400, 900), (580, 22, 28))]
    assert median_round(rounds) == {"shown": 580, "dropped": 20,
                                    "p50_p99_ms": {"features": (22, 30), "displayed": (1, 2)}}
