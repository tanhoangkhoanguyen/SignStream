"""Environment checks. Each test guards a failure that would otherwise surface
deep inside ETL or training with a confusing error."""

import re
import sys
from importlib import metadata
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]


def _pins():
    pins = {}
    for line in (ROOT / "requirements.txt").read_text().splitlines():
        line = line.split("#")[0].strip()
        if line:
            name, version = line.split("==")
            pins[name] = version
    return pins


def test_python_version_matches_pin():
    # PATH may resolve to another interpreter (e.g. MSYS Python 3.14).
    pinned = (ROOT / ".python-version").read_text().strip()
    assert f"{sys.version_info.major}.{sys.version_info.minor}" == pinned


def test_running_inside_project_venv():
    assert Path(sys.prefix).resolve() == (ROOT / ".venv").resolve()


@pytest.mark.parametrize("name,version", _pins().items())
def test_installed_version_matches_pin(name, version):
    assert metadata.version(name) == version


def test_single_opencv_distribution():
    # Two opencv wheels overwrite each other's cv2 module.
    candidates = [
        "opencv-python",
        "opencv-python-headless",
        "opencv-contrib-python",
        "opencv-contrib-python-headless",
    ]
    installed = []
    for name in candidates:
        try:
            metadata.version(name)
            installed.append(name)
        except metadata.PackageNotFoundError:
            pass
    assert installed == ["opencv-contrib-python"]


def test_numpy_abi_shared_by_cv2_and_torch():
    # Catches "compiled against numpy 1.x" ABI breaks after an upgrade.
    import cv2
    import torch

    img = np.zeros((4, 4, 3), np.uint8)
    assert cv2.cvtColor(img, cv2.COLOR_BGR2RGB).shape == (4, 4, 3)
    t = torch.from_numpy(img)
    img[0, 0, 0] = 7
    assert t[0, 0, 0].item() == 7  # shares memory, no copy


def test_opencv_video_roundtrip(tmp_path):
    # ETL depends on the wheel's bundled video codec.
    import cv2

    path = str(tmp_path / "clip.mp4")
    w, h, n = 64, 48, 10
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
    assert writer.isOpened()
    for i in range(n):
        writer.write(np.full((h, w, 3), i * 20, np.uint8))
    writer.release()

    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    assert len(frames) == n
    assert frames[0].shape == (h, w, 3)


def test_onnxruntime_cpu_provider():
    import onnxruntime as ort

    assert "CPUExecutionProvider" in ort.get_available_providers()


def test_torch_export_runs_in_onnxruntime(tmp_path):
    # Catches a missing exporter dependency (onnxscript) and an IR/opset
    # version newer than this onnxruntime supports.
    import onnxruntime as ort
    import torch

    torch.manual_seed(0)
    model = torch.nn.Linear(4, 2).eval()
    x = torch.randn(1, 4)
    path = str(tmp_path / "linear.onnx")
    # verbose=False: the exporter prints emoji, which crashes a cp1252 console.
    torch.onnx.export(model, (x,), path, verbose=False)

    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    out = sess.run(None, {sess.get_inputs()[0].name: x.numpy()})[0]
    np.testing.assert_allclose(out, model(x).detach().numpy(), atol=1e-5)


def test_mediapipe_tasks_api_available():
    # mediapipe 1.1.0 has no mp.solutions; baseline ETL must use Tasks API.
    from mediapipe.tasks.python import vision

    assert hasattr(vision, "HandLandmarker")


def test_requirements_are_exact_pins():
    for line in (ROOT / "requirements.txt").read_text().splitlines():
        line = line.split("#")[0].strip()
        if line:
            assert re.fullmatch(r"[A-Za-z0-9_.\-]+==[\w.+]+", line), line
