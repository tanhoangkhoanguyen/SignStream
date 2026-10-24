"""Record labeled webcam takes (see data/PROTOCOL.md).

Takes are saved as data/raw/self/<label>/<session>_<idx>.mkv.

    uv run python -m signstream.data.record --label nue --session s1 --seconds N
"""

import argparse
import os
import re
import sys
import time
from pathlib import Path

import cv2

from signstream.data.labels import LABELS
from signstream.paths import ROOT

RAW_DIR = ROOT / "data" / "raw" / "self"

WIDTH, HEIGHT, FPS = 640, 480, 30
MIN_FPS = 28  # webcams drop FPS in dim light; such takes play back too fast
COUNTDOWN_SECONDS = 10  # time to form the sign before recording starts

WINDOW = "record"
KEY_RECORD, KEY_DISCARD = ord(" "), ord("d")
KEYS_QUIT = (ord("q"), 27)  # 27 = Esc
HELP = "SPACE record  D discard last  Q quit"

_SESSION_RE = re.compile(r"s\d+")
_TAKE_RE = re.compile(r"s\d+_(\d{3,})\.mkv")


def check_args(label: str, session: str) -> None:
    if label not in LABELS:
        raise ValueError(f"unknown label {label!r}, expected one of {LABELS}")
    if not _SESSION_RE.fullmatch(session):
        raise ValueError(f"session must look like s1, s2, ... (got {session!r})")


def take_path(label_dir: Path, session: str, idx: int) -> Path:
    return label_dir / f"{session}_{idx:03d}.mkv"


def next_index(label_dir: Path, session: str) -> int:
    """Highest existing index + 1, so a new take never overwrites an old one."""
    used = [
        int(m[1])
        for p in label_dir.glob(f"{session}_*.mkv")
        if (m := _TAKE_RE.fullmatch(p.name))
    ]
    return max(used, default=0) + 1


class LowFpsError(RuntimeError):
    pass


def open_camera(index: int = 0) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(index, cv2.CAP_MSMF)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open camera {index}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, FPS)
    ok, frame = False, None
    for _ in range(10):  # first frames are often dark while exposure settles
        ok, frame = cap.read()
    if not ok or frame.shape[:2] != (HEIGHT, WIDTH):
        cap.release()
        raise RuntimeError(f"camera {index} does not give {WIDTH}x{HEIGHT} frames")
    return cap


def record_take(cap, path: Path, seconds: float, on_frame=None) -> float:
    """Stream one take to disk and return the measured FPS.

    Writes to a .part file and renames it only when complete, so a crash or a
    low-FPS take never leaves a bad file in the dataset.
    """
    n = round(seconds * FPS)
    tmp = path.with_name(f"{path.stem}.part.mkv")
    # HuffYUV: lossless (extraction sees the camera's exact pixels) and fast
    # enough to encode inside the 33 ms frame budget (FFV1 is not).
    writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"HFYU"), FPS, (WIDTH, HEIGHT))
    if not writer.isOpened():
        raise RuntimeError(f"cannot write {tmp}")
    fps = 0.0
    try:
        for i in range(n):
            ok, frame = cap.read()
            # VideoWriter only warns on wrong-size frames, so check each.
            if not ok or frame.shape[:2] != (HEIGHT, WIDTH):
                raise RuntimeError(f"bad camera frame {i}/{n}")
            if i == 0:
                start = time.perf_counter()  # skip the wait for the first frame
            writer.write(frame)
            if on_frame:
                on_frame(frame)
        fps = (n - 1) / (time.perf_counter() - start)
    finally:
        writer.release()
        if fps < MIN_FPS:
            tmp.unlink(missing_ok=True)
    if fps < MIN_FPS:
        raise LowFpsError(f"camera ran at {fps:.1f} fps (< {MIN_FPS}); add light")
    os.replace(tmp, path)
    return fps


def show(frame, lines, color=(0, 255, 0), wait=False) -> int:
    """Draw a mirrored preview (saved takes stay unmirrored) and return the key."""
    view = cv2.flip(frame, 1)
    for i, text in enumerate(lines):
        cv2.putText(view, text, (10, 30 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    cv2.imshow(WINDOW, view)
    # pollKey refreshes the window without sleeping; waitKey(1) paces the idle loop.
    return (cv2.waitKey(1) if wait else cv2.pollKey()) & 0xFF


def read(cap):
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError("camera stopped returning frames")
    return frame


def run(cap, root: Path, label: str, session: str, seconds: float,
        countdown: float = COUNTDOWN_SECONDS) -> None:
    """Interactive loop for one label. The disk is scanned once; idx counts in memory."""
    label_dir = root / label
    label_dir.mkdir(parents=True, exist_ok=True)
    idx, saved, status = next_index(label_dir, session), [], ""
    while True:
        info = f"{label}  next {session}_{idx:03d}  {seconds:g} s"
        key = show(read(cap), [info, HELP, status], wait=True)
        if key in KEYS_QUIT or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            return
        if key == KEY_DISCARD and saved:
            saved.pop().unlink()
            idx -= 1
            status = f"discarded {session}_{idx:03d}"
        elif key == KEY_RECORD:
            end = time.perf_counter() + countdown
            while (left := end - time.perf_counter()) > 0:
                show(read(cap), [f"{label}: {left:.1f}"], (0, 255, 255))
            path = take_path(label_dir, session, idx)
            try:
                fps = record_take(cap, path, seconds, lambda f: show(f, ["REC"], (0, 0, 255)))
            except LowFpsError as e:
                status = str(e)
                continue
            saved.append(path)
            idx += 1
            status = f"saved {path.name} ({fps:.1f} fps)"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Record webcam takes for one label.")
    p.add_argument("--label", required=True, help=", ".join(LABELS))
    p.add_argument("--session", required=True, help="s1, s2, s3, ...")
    p.add_argument("--camera", type=int, default=0, help="camera index (default 0)")
    p.add_argument("--seconds", type=float, required=True, help="take length")
    args = p.parse_args(argv)
    try:
        check_args(args.label, args.session)
    except ValueError as e:
        p.error(str(e))  # exits with code 2
    if round(args.seconds * FPS) < 2:  # FPS is measured between frames
        p.error("--seconds must cover at least 2 frames")

    try:
        cap = open_camera(args.camera)
        try:
            run(cap, RAW_DIR, args.label, args.session, args.seconds)
        finally:
            cap.release()
            cv2.destroyAllWindows()
    except RuntimeError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
