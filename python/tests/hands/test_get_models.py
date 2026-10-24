"""Tests for get_models.fetch, using local file:// URLs (no network)."""

import hashlib

import pytest

from signstream.hands.get_models import fetch


@pytest.fixture
def source(tmp_path):
    src = tmp_path / "src.task"
    src.write_bytes(b"model bytes")
    return src.as_uri(), hashlib.sha256(b"model bytes").hexdigest()


def test_downloads_and_verifies(tmp_path, source):
    url, digest = source
    out = tmp_path / "models" / "m.task"
    assert fetch(url, out, digest) is True
    assert out.read_bytes() == b"model bytes"


def test_skips_when_already_there(tmp_path, source):
    url, digest = source
    out = tmp_path / "m.task"
    out.write_bytes(b"model bytes")
    assert fetch("file:///does/not/exist", out, digest) is False


def test_bad_hash_keeps_old_file_and_leaves_no_tmp(tmp_path, source):
    url, _ = source
    out = tmp_path / "out" / "m.task"
    out.parent.mkdir()
    out.write_bytes(b"old model")
    with pytest.raises(ValueError, match="sha256"):
        fetch(url, out, "0" * 64)
    assert out.read_bytes() == b"old model"
    assert [p.name for p in out.parent.iterdir()] == ["m.task"]


def test_replaces_corrupt_file(tmp_path, source):
    url, digest = source
    out = tmp_path / "m.task"
    out.write_bytes(b"corrupt")
    assert fetch(url, out, digest) is True
    assert out.read_bytes() == b"model bytes"
