"""Convert the two models inside models/hand_landmarker.task to ONNX (docs/MODELS.md).

Needs TensorFlow, so it runs in a throwaway env, not the project venv:

    uv run --isolated --no-project --python 3.12 --with tf2onnx==1.17.0 \
        --with tensorflow-cpu==2.21.0 --with onnxruntime==1.31.0 python python/convert_models.py

Same .task as the Python extractor, so both run the same weights. Each ONNX
model must match its TFLite original on random and real-hand inputs, within a
per-output tolerance (TOLERANCE).
"""

import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import tensorflow as tf
import tf2onnx

from get_models import HAND_LANDMARKER, MODELS_DIR, fetch

OPSET = 17
N_RANDOM = 20
# MediaPipe's own test photos of real hands, so the check also covers the
# activations real input produces (larger errors than noise).
IMAGES = {
    "right_hands.jpg": "4b5134daa4cb60465535239535f9f74c2842aba3aa5fd30bf04ef5678f93d87f",
    "left_hands.jpg": "240c082e80128ff1ca8a83ce645e2ba4d8bc30f0967b7991cf5fa375bab489e1",
}
IMAGE_URL = "https://storage.googleapis.com/mediapipe-assets/"
# Max abs difference per output, in that output's units. Pixel outputs get 1%
# of the strictest downstream budget (landmarks within 1 px, #19); scores are
# compared to thresholds such as 0.5.
TOLERANCE = {
    "hand_detector": {
        "Identity": 1e-2,    # box + 7 keypoints, input pixels
        "Identity_1": 1e-3,  # score logits (probability error <= 2.5e-4)
    },
    "hand_landmarks_detector": {
        "Identity": 1e-2,    # 21 landmarks, input pixels
        "Identity_1": 1e-4,  # presence probability
        "Identity_2": 1e-4,  # handedness probability
        "Identity_3": 1e-4,  # world landmarks, metres
    },
}


def check_inputs(images: list[Path], size: int) -> list[np.ndarray]:
    """N_RANDOM noise images, plus each photo whole and in halves; RGB in [0, 1]."""
    rng = np.random.default_rng(0)
    out = [rng.random((1, size, size, 3), dtype=np.float32) for _ in range(N_RANDOM)]
    for path in images:
        rgb = tf.io.decode_jpeg(path.read_bytes())
        half = rgb.shape[1] // 2
        for part in (rgb, rgb[:, :half], rgb[:, half:]):
            out.append(tf.image.resize(part[None], (size, size)).numpy() / 255)
    return out


def max_diffs(tflite: Path, onnx_path: Path, images: list[Path]) -> dict[str, float]:
    """Largest |ONNX Runtime - TFLite| per output over all test inputs."""
    interp = tf.lite.Interpreter(model_path=str(tflite))
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    diffs = {}
    for x in check_inputs(images, inp["shape"][1]):
        interp.set_tensor(inp["index"], x)
        interp.invoke()
        out = dict(zip((o.name for o in sess.get_outputs()),
                       sess.run(None, {sess.get_inputs()[0].name: x})))
        for t in interp.get_output_details():
            d = float(np.abs(out[t["name"]] - interp.get_tensor(t["index"])).max())
            diffs[t["name"]] = max(diffs.get(t["name"], 0.0), d)
    return diffs


def main() -> int:
    if not HAND_LANDMARKER.is_file():
        print(f"error: {HAND_LANDMARKER} not found, run get_models.py first", file=sys.stderr)
        return 1
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(HAND_LANDMARKER) as task:
        images = [Path(tmp) / name for name in IMAGES]
        for path in images:
            fetch(IMAGE_URL + path.name, path, IMAGES[path.name])
        for name, tolerance in TOLERANCE.items():
            tflite = Path(task.extract(f"{name}.tflite", tmp))
            onnx_path = MODELS_DIR / f"{name}.onnx"
            tf2onnx.convert.from_tflite(str(tflite), opset=OPSET, output_path=str(onnx_path))
            onnx.checker.check_model(onnx_path)
            diffs = max_diffs(tflite, onnx_path, images)
            bad = (sorted(diffs) if diffs.keys() != tolerance.keys()
                   else {k: d for k, d in diffs.items() if d > tolerance[k]})
            if bad:
                onnx_path.unlink()
                print(f"error: {name} does not match TFLite: {bad}", file=sys.stderr)
                return 1
            print(f"{onnx_path.name}: max abs diff vs TFLite "
                  + ", ".join(f"{k} {d:.1e} (<= {tolerance[k]:.0e})" for k, d in diffs.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
