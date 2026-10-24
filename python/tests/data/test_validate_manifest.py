"""Tests for validate_manifest: every broken take is caught, good ones pass."""

import csv
import re
import shutil
import subprocess

import cv2
import numpy as np
import pytest

from signstream.data import record
from signstream.data import validate_manifest as vm
from signstream.data.labels import LABELS
from signstream.data.validate_manifest import check_all, probe, report
from signstream.paths import ROOT


def write_take(path, frames=30, size=(vm.WIDTH, vm.HEIGHT), fps=vm.FPS, codec=vm.CODEC):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, size)
    for i in range(frames):
        w.write(np.full((size[1], size[0], 3), i % 256, np.uint8))
    w.release()


class Cam:
    def read(self):
        return True, np.zeros((vm.HEIGHT, vm.WIDTH, 3), np.uint8)


@pytest.fixture(scope="module")
def good(tmp_path_factory):
    # Written by record.py itself, so the checks here match what it records.
    p = tmp_path_factory.mktemp("takes") / "good.mkv"
    record.record_take(Cam(), p, seconds=1.0)
    return p


def test_good_take_passes(good):
    assert probe(good) is None


def test_any_length_passes(tmp_path):
    # Take length is set per run, so there is no expected frame count.
    p = tmp_path / "short.mkv"
    write_take(p, frames=7)
    assert probe(p) is None


def test_missing(tmp_path):
    assert probe(tmp_path / "nope.mkv") == "missing"


def test_empty_file(tmp_path):
    p = tmp_path / "empty.mkv"
    p.touch()
    assert probe(p) in ("cannot open", "no decodable frames")


def test_garbage_bytes(tmp_path):
    p = tmp_path / "garbage.mkv"
    p.write_bytes(np.random.default_rng(0).bytes(50_000))
    assert probe(p) in ("cannot open", "no decodable frames")


def test_truncated_take(tmp_path, good):
    # A copy cut in half, e.g. disk full or killed mid-copy. It still opens.
    p = tmp_path / "cut.mkv"
    p.write_bytes(good.read_bytes()[: good.stat().st_size // 2])
    assert re.fullmatch(r"\d+ of 30 frames decode", probe(p))


def test_lossy_codec(tmp_path):
    p = tmp_path / "lossy.mkv"
    write_take(p, codec="mp4v")
    assert probe(p) == "codec FMP4, expected HFYU"


def test_wrong_resolution(tmp_path):
    p = tmp_path / "hd.mkv"
    write_take(p, size=(1280, 720))
    assert "1280x720" in probe(p)


def test_wrong_fps(tmp_path):
    p = tmp_path / "slow.mkv"
    write_take(p, fps=15)
    assert "15.00 fps" in probe(p)


def test_check_all_reports_only_bad_and_matches_sequential(tmp_path, good):
    shutil.copy(good, tmp_path / "a.mkv")
    shutil.copy(good, tmp_path / "b.mkv")
    (tmp_path / "c.mkv").write_bytes(b"not a video")
    rows = [{"path": n} for n in ("a.mkv", "missing.mkv", "b.mkv", "c.mkv")]
    bad = check_all(rows, tmp_path, workers=4)
    assert set(bad) == {"missing.mkv", "c.mkv"}
    assert bad == {r["path"]: p for r in rows if (p := probe(tmp_path / r["path"]))}


# --- main ------------------------------------------------------------------


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setattr(vm, "ROOT", tmp_path)
    monkeypatch.setattr(vm, "MANIFEST", tmp_path / "manifest.csv")
    monkeypatch.setattr(vm, "REPORT", tmp_path / "report.txt")
    return tmp_path


def write_manifest(root, paths):
    with (root / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["take_id", "path", "label", "split"])
        w.writeheader()
        w.writerows({"take_id": p, "path": p, "label": "nue", "split": "train"} for p in paths)


def test_main_all_good_exits_0(project, good):
    shutil.copy(good, project / "a.mkv")
    write_manifest(project, ["a.mkv"])
    assert vm.main() == 0


def test_main_bad_take_exits_1_and_names_it(project, good, capsys):
    shutil.copy(good, project / "a.mkv")
    (project / "b.mkv").write_bytes(b"x")
    write_manifest(project, ["a.mkv", "b.mkv"])
    assert vm.main() == 1
    assert "b.mkv" in capsys.readouterr().out
    # The report is still written, so the bad take can be found later.
    assert "  b.mkv: " in (project / "report.txt").read_text(encoding="utf-8")


def test_main_missing_manifest_exits_1(project):
    assert vm.main() == 1


# --- report ----------------------------------------------------------------


def rows(label, train=0, val=0, test=0):
    return [{"label": label, "split": s, "path": f"{label}/{s}{i}"}
            for s, n in (("train", train), ("val", val), ("test", test)) for i in range(n)]


def table(text):
    """{label: [train, val, test, total]} parsed from the report table."""
    out = {}
    for line in text.splitlines():
        parts = line.split()
        if parts and parts[0] in (*LABELS,):
            out[parts[0]] = [int(x) for x in parts[1:]]
    return out


def test_report_counts_every_label_even_empty():
    text = report(rows("nue", 48, 6, 6) + rows("yuta", 10, 1, 1), {})
    t = table(text)
    assert list(t) == list(LABELS)  # all labels, in LABELS order
    assert t["nue"] == [48, 6, 6, 60]
    assert t["yuta"] == [10, 1, 1, 12]
    assert t["idle"] == [0, 0, 0, 0]
    assert text.startswith("takes: 72  bad: 0\n")


def test_report_flags_empty_splits_only():
    # Data amount is the user's call: few takes is fine, an empty split is not.
    full = [r for label in LABELS for r in rows(label, 3, 1, 1)]
    text = report([r for r in full if r["label"] != "nue"] + rows("nue", 1, 1, 0), {})
    assert "Empty split: nue (test)" in text
    assert "Below" not in text


def test_report_clean_when_every_split_has_takes():
    text = report([r for label in LABELS for r in rows(label, 1, 1, 1)], {})
    assert "Empty split" not in text and "Bad" not in text


def test_report_lists_bad_takes():
    text = report(rows("nue", 1), {"data/raw/self/nue/s1_001.mkv": "cannot open"})
    assert "bad: 1" in text
    assert "  data/raw/self/nue/s1_001.mkv: cannot open" in text


def test_report_independent_of_row_order():
    # Same data must give a byte-identical report, or the committed file churns.
    r = rows("nue", 5, 1, 1) + rows("idle", 3, 1, 1)
    assert report(r, {}) == report(r[::-1], {})


def test_report_file_is_not_gitignored():
    # #12 says the report is committed; data/* is ignored by default.
    res = subprocess.run(["git", "check-ignore", "-q", "data/manifest_report.txt"], cwd=ROOT)
    assert res.returncode == 1  # 1 = not ignored
