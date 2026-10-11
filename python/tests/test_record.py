"""Tests for record.py naming logic and the label list."""

import re
from pathlib import Path

import pytest

from labels import LABELS
from record import check_args, next_index, take_path

PROTOCOL = Path(__file__).resolve().parents[2] / "data" / "PROTOCOL.md"


def touch(d: Path, *names: str) -> None:
    d.mkdir(parents=True, exist_ok=True)
    for n in names:
        (d / n).touch()


# --- labels ----------------------------------------------------------------


def test_labels_unique():
    assert len(LABELS) == len(set(LABELS))


def test_labels_are_safe_folder_names():
    for label in LABELS:
        assert re.fullmatch(r"[a-z][a-z0-9_]*", label), label


def test_labels_match_protocol():
    # Drift between code and PROTOCOL.md means takes get recorded under a
    # name the rest of the pipeline doesn't know.
    text = PROTOCOL.read_text(encoding="utf-8")
    section = text.split("## Labels", 1)[1].split("### Combos", 1)[0]
    documented = re.findall(r"^\| `([a-z0-9_]+)`", section, flags=re.M)
    assert documented == list(LABELS)


# --- check_args ------------------------------------------------------------


@pytest.mark.parametrize("label", LABELS)
def test_check_args_accepts_every_label(label):
    check_args(label, "s1")


@pytest.mark.parametrize("label", ["", "Nue", "nue ", "tiger", "../nue"])
def test_check_args_rejects_unknown_label(label):
    with pytest.raises(ValueError, match="label"):
        check_args(label, "s1")


@pytest.mark.parametrize("session", ["", "1", "S1", "s", "s1 ", "s1/..", "session1"])
def test_check_args_rejects_bad_session(session):
    with pytest.raises(ValueError, match="session"):
        check_args("nue", session)


# --- take_path -------------------------------------------------------------


def test_take_path_format(tmp_path):
    assert take_path(tmp_path, "s1", 7) == tmp_path / "s1_007.mkv"
    assert take_path(tmp_path, "s2", 1234) == tmp_path / "s2_1234.mkv"


# --- next_index ------------------------------------------------------------


def test_next_index_missing_dir_starts_at_1(tmp_path):
    assert next_index(tmp_path / "nope", "s1") == 1


def test_next_index_empty_dir_starts_at_1(tmp_path):
    assert next_index(tmp_path, "s1") == 1


def test_next_index_after_existing(tmp_path):
    touch(tmp_path, "s1_001.mkv", "s1_002.mkv")
    assert next_index(tmp_path, "s1") == 3


def test_next_index_never_fills_gaps(tmp_path):
    # Filling gap 2 would be fine, but max+1 is simpler and never overwrites.
    touch(tmp_path, "s1_001.mkv", "s1_005.mkv")
    assert next_index(tmp_path, "s1") == 6


def test_next_index_is_per_session(tmp_path):
    # s10 must not count as s1 (prefix trap).
    touch(tmp_path, "s2_009.mkv", "s10_050.mkv", "s1_003.mkv")
    assert next_index(tmp_path, "s1") == 4
    assert next_index(tmp_path, "s10") == 51
    assert next_index(tmp_path, "s3") == 1


def test_next_index_ignores_unrelated_files(tmp_path):
    touch(tmp_path, "s1_abc.mkv", "s1_02.mkv", "s1_009.avi", "s1_009.mp4", "s1_009.mkv.tmp")
    assert next_index(tmp_path, "s1") == 1


def test_next_index_past_999(tmp_path):
    # A 3-digit-only pattern would miss s1_1000 and overwrite it forever.
    touch(tmp_path, "s1_999.mkv", "s1_1000.mkv")
    assert next_index(tmp_path, "s1") == 1001
