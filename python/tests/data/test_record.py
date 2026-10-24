"""Tests for record.py and the label list."""

import re
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from signstream.data import record
from signstream.data.labels import LABELS
from signstream.data.record import (
    FPS, HEIGHT, MIN_FPS, WIDTH, LowFpsError, check_args, next_index, record_take, take_path,
)
from signstream.paths import ROOT

PROTOCOL = ROOT / "data" / "PROTOCOL.md"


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


# --- record_take (fake camera, no hardware) --------------------------------


class FakeCam:
    """Returns `frames` frames of `shape`, sleeping `delay` s per read."""

    def __init__(self, frames=10_000, delay=0.0, shape=(HEIGHT, WIDTH, 3)):
        self.left, self.delay, self.shape = frames, delay, shape

    def read(self):
        if self.left == 0:
            return False, None
        self.left -= 1
        if self.delay:
            time.sleep(self.delay)
        return True, np.full(self.shape, self.left % 256, np.uint8)

    def release(self):
        self.released = True


class ListCam:
    """Returns the given frames in order."""

    def __init__(self, frames):
        self.frames = iter(frames)

    def read(self):
        return True, next(self.frames)


def frame_count(path):
    cap = cv2.VideoCapture(str(path))
    assert cap.isOpened(), path
    n = 0
    while cap.read()[0]:
        n += 1
    size = (cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return n, size


def no_files(d):
    return list(d.iterdir()) == []


def test_record_take_writes_full_take(tmp_path):
    path = tmp_path / "s1_001.mkv"
    fps = record_take(FakeCam(), path, seconds=1.0)
    assert fps >= MIN_FPS
    assert frame_count(path) == (FPS, (WIDTH, HEIGHT))
    assert [p.name for p in tmp_path.iterdir()] == ["s1_001.mkv"]  # no .part left


def test_record_take_is_lossless(tmp_path):
    # Landmarks are extracted from the saved take, so it must be the camera's
    # exact pixels. Noise frames: any lossy codec would change them.
    frames = np.random.default_rng(0).integers(0, 256, (6, HEIGHT, WIDTH, 3), np.uint8)
    path = tmp_path / "s1_001.mkv"
    record_take(ListCam(frames), path, seconds=0.2)
    cap = cv2.VideoCapture(str(path))
    for want in frames:
        ok, got = cap.read()
        assert ok and np.array_equal(got, want)
    assert not cap.read()[0]
    cap.release()


def test_record_take_calls_on_frame_per_frame(tmp_path):
    seen = []
    record_take(FakeCam(), tmp_path / "s1_001.mkv", seconds=1.0, on_frame=seen.append)
    assert len(seen) == FPS


def test_record_take_camera_dies_leaves_nothing(tmp_path):
    with pytest.raises(RuntimeError, match="bad camera frame"):
        record_take(FakeCam(frames=5), tmp_path / "s1_001.mkv", seconds=1.0)
    assert no_files(tmp_path)


def test_record_take_wrong_frame_size_leaves_nothing(tmp_path):
    # VideoWriter only logs a warning and writes a broken file.
    with pytest.raises(RuntimeError, match="bad camera frame"):
        record_take(FakeCam(shape=(720, 1280, 3)), tmp_path / "s1_001.mkv", seconds=1.0)
    assert no_files(tmp_path)


def test_record_take_low_fps_leaves_nothing(tmp_path):
    # 20 fps camera: 0.5 s take = 15 frames, ~0.75 s to run.
    with pytest.raises(LowFpsError):
        record_take(FakeCam(delay=1 / 20), tmp_path / "s1_001.mkv", seconds=0.5)
    assert no_files(tmp_path)


def test_record_take_missing_dir_fails_loudly(tmp_path):
    with pytest.raises(RuntimeError, match="cannot write"):
        record_take(FakeCam(), tmp_path / "nope" / "s1_001.mkv", seconds=1.0)


# --- run (interactive loop, GUI faked) -------------------------------------


@pytest.fixture
def keys(monkeypatch):
    """Feed idle-loop keypresses from a list; 'q' once it runs out."""
    script = []
    monkeypatch.setattr(cv2, "imshow", lambda *a: None)
    monkeypatch.setattr(cv2, "pollKey", lambda: -1)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *a: 1.0)
    monkeypatch.setattr(cv2, "waitKey", lambda ms: ord(script.pop(0) if script else "q"))
    return script


def run(tmp_path, cam=None, label="nue", seconds=0.2):
    record.run(cam or FakeCam(), tmp_path, label, "s1", seconds, countdown=0)


def names(d):
    return sorted(p.name for p in d.iterdir())


def test_run_records_each_space(tmp_path, keys):
    keys += "  "
    run(tmp_path)
    assert names(tmp_path / "nue") == ["s1_001.mkv", "s1_002.mkv"]


def test_run_resumes_after_existing_takes(tmp_path, keys):
    touch(tmp_path / "nue", "s1_005.mkv")
    keys += " "
    run(tmp_path)
    assert names(tmp_path / "nue") == ["s1_005.mkv", "s1_006.mkv"]


def test_run_discard_deletes_last_and_reuses_index(tmp_path, keys):
    keys += "  d "
    run(tmp_path)
    assert names(tmp_path / "nue") == ["s1_001.mkv", "s1_002.mkv"]


def test_run_discard_never_deletes_older_takes(tmp_path, keys):
    # Discard only undoes takes from this run, not files already on disk.
    touch(tmp_path / "nue", "s1_001.mkv")
    keys += "dd"
    run(tmp_path)
    assert names(tmp_path / "nue") == ["s1_001.mkv"]


def test_run_low_fps_skips_take_and_keeps_index(tmp_path, keys):
    keys += " "
    run(tmp_path, cam=FakeCam(delay=1 / 20))
    assert names(tmp_path / "nue") == []


@pytest.mark.parametrize("quit_key", ["q", ""])
def test_run_quit_keys(tmp_path, keys, quit_key):
    keys += quit_key + " "  # the space after quit must not record
    run(tmp_path)
    assert names(tmp_path / "nue") == []


def test_run_window_closed_quits(tmp_path, keys, monkeypatch):
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *a: 0.0)
    keys += " "
    run(tmp_path)
    assert names(tmp_path / "nue") == []


def test_run_camera_dies_raises(tmp_path, keys):
    keys += " "
    with pytest.raises(RuntimeError, match="camera"):
        run(tmp_path, cam=FakeCam(frames=3))
    assert names(tmp_path / "nue") == []


def test_run_take_has_requested_length(tmp_path, keys):
    keys += " "
    run(tmp_path, seconds=0.5)
    assert frame_count(tmp_path / "nue" / "s1_001.mkv")[0] == 15


# --- main (CLI) ------------------------------------------------------------


@pytest.fixture
def cli(monkeypatch, tmp_path, keys):
    """main() with a fake camera and data/raw/self redirected to tmp_path."""
    cams = []

    def fake_open(index):
        cams.append(FakeCam())
        return cams[-1]

    monkeypatch.setattr(record, "open_camera", fake_open)
    monkeypatch.setattr(record, "RAW_DIR", tmp_path)
    monkeypatch.setattr(record.run, "__defaults__", (0,))  # countdown
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    return cams


@pytest.mark.parametrize("argv", [
    ["--label", "tiger", "--session", "s1", "--seconds", "1"],  # unknown label
    ["--label", "nue", "--session", "1", "--seconds", "1"],     # bad session
    ["--label", "nue", "--seconds", "1"],                       # missing session
    ["--label", "nue", "--session", "s1"],                      # missing seconds
    ["--label", "nue", "--session", "s1", "--seconds", "0"],    # empty take
    ["--label", "nue", "--session", "s1", "--seconds", "-1"],
])
def test_main_rejects_bad_args_before_opening_camera(cli, argv):
    with pytest.raises(SystemExit) as e:
        record.main(argv)
    assert e.value.code == 2
    assert cli == []  # camera never opened


def test_main_records_and_releases_camera(cli, keys, tmp_path):
    keys += " "
    assert record.main(["--label", "nue", "--session", "s2", "--seconds", "0.2"]) == 0
    assert names(tmp_path / "nue") == ["s2_001.mkv"]
    assert cli[0].released


def test_main_camera_error_exits_1(cli, monkeypatch, capsys):
    def broken(index):
        raise RuntimeError("camera 3 does not give 640x480 frames")

    monkeypatch.setattr(record, "open_camera", broken)
    assert record.main(["--label", "nue", "--session", "s1", "--seconds", "1", "--camera", "3"]) == 1
    assert "camera 3" in capsys.readouterr().err
