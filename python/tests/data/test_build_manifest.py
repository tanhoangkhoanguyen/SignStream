"""Tests for build_manifest: scan, split, write."""

import csv
import random
from collections import Counter
from pathlib import Path

import pytest

from signstream.data import build_manifest
from signstream.data.build_manifest import COLUMNS, assign_splits, scan, write_manifest


def make(raw: Path, *rels: str) -> None:
    for rel in rels:
        p = raw / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.touch()


def test_scan_row_fields(tmp_path):
    make(tmp_path, "self/nue/s1_007.mkv")
    takes, unexpected = scan(tmp_path)
    assert takes == [{
        "take_id": "self/nue/s1_007",
        "path": "data/raw/self/nue/s1_007.mkv",
        "label": "nue",
        "source": "self",
        "group": "s1",
    }]
    assert unexpected == []


def test_scan_every_file_is_take_or_unexpected(tmp_path):
    # The acceptance rule: nothing under data/raw is silently skipped.
    good = ["self/nue/s1_001.mkv", "self/idle/s2_010.mkv", "self/uro/s3_1000.mkv"]
    bad = [
        "self/nue/s1_002.part.mkv",   # crashed recording
        "self/nue/s1_02.mkv",         # 2-digit idx
        "self/nue/S1_003.mkv",        # uppercase session
        "self/nue/s1_004.avi",
        "self/nue/s1_005.mp4",        # old clip format
        "self/tiger/s1_001.mkv",      # unknown label
        "self/s1_001.mkv",            # missing label dir
        "self/nue/extra/s1_001.mkv",  # too deep
        "other/nue/s1_001.mkv",       # unknown source
        "s1_001.mkv",
    ]
    make(tmp_path, *good, *bad)
    takes, unexpected = scan(tmp_path)
    assert sorted(c["take_id"] + ".mkv" for c in takes) == sorted(good)
    assert unexpected == sorted(bad)
    assert len(takes) + len(unexpected) == len(good) + len(bad)


def test_scan_ignores_os_junk(tmp_path):
    make(tmp_path, "self/nue/Thumbs.db", "self/nue/desktop.ini", "self/.DS_Store")
    assert scan(tmp_path) == ([], [])


def test_scan_empty_or_missing_dir(tmp_path):
    assert scan(tmp_path) == ([], [])
    assert scan(tmp_path / "nope") == ([], [])


def test_scan_natural_order(tmp_path):
    # LABELS order, then s2 before s10, then numeric idx. Stable order = stable diffs.
    make(tmp_path, "self/idle/s1_001.mkv", "self/nue/s10_001.mkv",
         "self/nue/s2_1000.mkv", "self/nue/s2_999.mkv", "self/unlimited_void/s3_001.mkv")
    ids = [c["take_id"] for c in scan(tmp_path)[0]]
    assert ids == [
        "self/unlimited_void/s3_001",
        "self/nue/s2_999",
        "self/nue/s2_1000",
        "self/nue/s10_001",
        "self/idle/s1_001",
    ]


def test_scan_take_ids_unique(tmp_path):
    make(tmp_path, *(f"self/{l}/s{s}_{i:03d}.mkv"
                     for l in ("nue", "yuta") for s in (1, 2) for i in range(1, 4)))
    ids = [c["take_id"] for c in scan(tmp_path)[0]]
    assert len(ids) == len(set(ids)) == 12


# --- assign_splits ---------------------------------------------------------


def fake_takes(per_label: dict[str, int]) -> list[dict]:
    return [
        {"take_id": f"self/{label}/s{1 + i % 3}_{i:03d}", "label": label}
        for label, n in per_label.items() for i in range(n)
    ]


def split_counts(takes):
    return Counter((c["label"], c["split"]) for c in takes)


def test_split_is_60_20_20_per_label():
    takes = fake_takes({"nue": 60, "yuta": 20, "idle": 40})
    assign_splits(takes)
    counts = split_counts(takes)
    for label, n in (("nue", 60), ("yuta", 20), ("idle", 40)):
        assert counts[label, "test"] == n // 5
        assert counts[label, "val"] == n // 5
        assert counts[label, "train"] == n - 2 * (n // 5)


def test_split_every_take_gets_exactly_one_valid_split():
    takes = fake_takes({"nue": 37, "uro": 3})
    assign_splits(takes)
    assert {c["split"] for c in takes} <= {"train", "val", "test"}
    assert all("split" in c for c in takes)


def test_split_rounds_half_up():
    # 25 takes x 10% -> 2.5 -> 3. Banker's round() would give 2.
    takes = fake_takes({"nue": 25})
    assign_splits(takes, test=0.1, val=0.1)
    assert split_counts(takes)["nue", "test"] == 3


def test_split_independent_of_input_order():
    # The manifest must not change because the filesystem listed files differently.
    a, b = fake_takes({"nue": 50, "yuta": 50}), fake_takes({"nue": 50, "yuta": 50})
    random.Random(0).shuffle(b)
    assign_splits(a)
    assign_splits(b)
    assert {c["take_id"]: c["split"] for c in a} == {c["take_id"]: c["split"] for c in b}


def test_split_mixes_sessions():
    # Test set should not be all one session (hash, not file order).
    takes = fake_takes({"nue": 60})
    assign_splits(takes)
    sessions = {c["take_id"].split("/")[-1][:2] for c in takes if c["split"] == "test"}
    assert len(sessions) >= 2


# --- write_manifest / main -------------------------------------------------


def test_write_manifest_roundtrip_and_no_tmp_left(tmp_path):
    make(tmp_path / "raw", "self/nue/s1_001.mkv", "self/idle/s2_002.mkv")
    takes, _ = scan(tmp_path / "raw")
    assign_splits(takes)
    out = tmp_path / "manifest.csv"
    out.write_text("old junk")  # must be replaced, not appended
    write_manifest(takes, out)
    with out.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert tuple(rows[0]) == COLUMNS
    assert rows == takes
    assert sorted(p.name for p in tmp_path.iterdir()) == ["manifest.csv", "raw"]


@pytest.fixture
def paths(tmp_path, monkeypatch):
    raw, out = tmp_path / "raw", tmp_path / "manifest.csv"
    monkeypatch.setattr(build_manifest, "RAW_DIR", raw)
    monkeypatch.setattr(build_manifest, "MANIFEST", out)
    return raw, out


def test_main_writes_manifest(paths):
    raw, out = paths
    make(raw, "self/nue/s1_001.mkv")
    assert build_manifest.main() == 0
    assert out.exists()


def test_main_unexpected_files_fail_and_keep_old_manifest(paths, capsys):
    raw, out = paths
    make(raw, "self/nue/s1_001.mkv", "self/nue/s1_002.part.mkv")
    out.write_text("previous good manifest")
    assert build_manifest.main() == 1
    assert out.read_text() == "previous good manifest"
    assert "self/nue/s1_002.part.mkv" in capsys.readouterr().err


def test_main_no_takes_fails(paths):
    assert build_manifest.main() == 1
    assert not paths[1].exists()
