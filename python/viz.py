"""Annotated frames for manual cleaning (docs/TRAINING.md, Clean).

    uv run python python/viz.py   # data/landmarks/ -> data/review/

Each frame kept by the automatic filter becomes data/review/<take_id>_<frame>.jpg.
Deleting an image drops that frame from training.
"""

import csv
import sys
from pathlib import Path

import cv2
import numpy as np

from build_manifest import MANIFEST, ROOT
from dataset import keep_frames
from shards import LANDMARKS_DIR, LandmarkStore

REVIEW_DIR = ROOT / "data" / "review"
EXPORTED = "exported.txt"  # take_ids already exported, one per line

# MediaPipe hand skeleton: thumb, 4 fingers, then the palm.
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (9, 10), (10, 11), (11, 12),
    (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
)
SLOT_COLORS = ((0, 0, 255), (255, 128, 0))  # BGR: slot 0 (right) red, slot 1 (left) blue


def draw_hands(image: np.ndarray, frame: np.ndarray) -> None:
    """Draw the present hands of a (2, 21, 4) frame onto a BGR image, in place."""
    for hand, color in zip(frame, SLOT_COLORS):
        if hand[0, 3] == 0:
            continue
        pts = np.rint(hand[:, :2]).astype(np.int32)
        for a, b in HAND_CONNECTIONS:
            cv2.line(image, pts[a], pts[b], color, 1, cv2.LINE_AA)
        for p in pts:
            cv2.circle(image, p, 3, color, -1)


def image_path(review_dir: Path, take_id: str, i: int) -> Path:
    return review_dir / f"{take_id}_{i:05d}.jpg"


def export_take(video: Path, frames: np.ndarray, keep: np.ndarray,
                review_dir: Path, take_id: str) -> None:
    """Write each kept frame of the take's video as a JPEG with its landmarks drawn."""
    image_path(review_dir, take_id, 0).parent.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    try:
        for i, (frame, kept) in enumerate(zip(frames, keep)):
            ok, image = cap.read() if kept else (cap.grab(), None)  # grab skips BGR conversion
            if not ok:
                raise OSError(f"{video}: frame {i} of {len(frames)} does not decode")
            if kept:
                draw_hands(image, frame)
                cv2.imwrite(str(image_path(review_dir, take_id, i)), image)
    finally:
        cap.release()


def export_all(manifest: Path, root: Path, landmarks: Path, review_dir: Path) -> int:
    """Export every manifest take not yet in exported.txt. Returns the count exported.

    Exported takes are skipped, so re-running never restores deleted images.
    """
    done_file = review_dir / EXPORTED
    done = set(done_file.read_text(encoding="utf-8").split()) if done_file.is_file() else set()
    with manifest.open(newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["take_id"] not in done]
    store = LandmarkStore(landmarks)
    for i, r in enumerate(rows, 1):
        frames = store.load_take(r["take_id"])
        export_take(root / r["path"], frames, keep_frames(frames, r["label"]),
                    review_dir, r["take_id"])
        with done_file.open("a", encoding="utf-8") as f:  # only once the take is complete
            f.write(r["take_id"] + "\n")
        print(f"[{i}/{len(rows)}] {r['take_id']}", flush=True)
    return len(rows)


def main() -> int:
    for path, hint in ((MANIFEST, "build_manifest.py"), (LANDMARKS_DIR / "index.csv", "extract.py")):
        if not path.is_file():
            print(f"error: {path} not found, run {hint} first", file=sys.stderr)
            return 1
    n = export_all(MANIFEST, ROOT, LANDMARKS_DIR, REVIEW_DIR)
    print(f"exported {n} takes to {REVIEW_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
