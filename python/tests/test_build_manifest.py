"""Tests for build_manifest.scan: every file under data/raw is a take or reported."""

from pathlib import Path

from build_manifest import scan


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
