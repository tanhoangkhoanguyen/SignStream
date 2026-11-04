"""Convert the hand models and the person detector to ONNX (docs/MODELS.md).

Needs TensorFlow, so it runs in a throwaway env, not the project venv (from
python/, so `-m` finds the package):

    uv run --isolated --no-project --directory python --python 3.12 --with tf2onnx==1.17.0 \
        --with tensorflow-cpu==2.21.0 --with onnxruntime==1.31.0 python -m signstream.hands.convert_models

Same .task as the Python extractor, so both run the same weights. Each ONNX
model must match its TFLite original on random inputs and real photos (hands
and a person), within a per-output tolerance (TOLERANCE); a model with a
dynamic batch (BATCHED) in batch 1 and in one batch of all inputs.
"""

import sys
import tempfile
import zipfile
from pathlib import Path

import flatbuffers
import numpy as np
import onnx
import onnxruntime as ort
import tensorflow as tf
import tf2onnx
from onnx import numpy_helper
from tensorflow.lite.python import schema_py_generated as schema

from signstream.hands.get_models import (
    HAND_LANDMARKER, IMAGE_URL, MODELS_DIR, POSE_IMAGES, POSE_LANDMARKER, TEST_IMAGES, fetch,
)

OPSET = 17
N_RANDOM = 20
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
    "pose_detector": {
        "Identity": 1e-2,    # box + 4 keypoints, input pixels
        "Identity_1": 1e-3,  # score logits
    },
}
TASKS = {"hand_detector": HAND_LANDMARKER, "hand_landmarks_detector": HAND_LANDMARKER,
         "pose_detector": POSE_LANDMARKER}
# Input range from each model's metadata (NormalizationOptions); others [0, 1].
INPUT_RANGE = {"pose_detector": (-1.0, 1.0)}
# Run on one crop per person (#67): batch axis dynamic.
BATCHED = {"hand_detector", "hand_landmarks_detector"}


def densify(tflite: Path) -> Path:
    """Dense copy of a model with sparse weights, or tflite itself if none.

    tf2onnx cannot convert sparse tensors or the DENSIFY ops that expand them
    (the pose detector has 38). Densifying stores the same values, so the
    copy computes the same outputs.
    """
    model = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(tflite.read_bytes(), 0))
    graph = model.subgraphs[0]
    sparse = [t for t in graph.tensors if t.sparsity is not None]
    if not sparse:
        return tflite
    for t in sparse:
        # The only layout seen: dense outer dimensions, last dimension CSR.
        dims = t.sparsity.dimMetadata
        if (t.sparsity.blockMap is not None
                or list(t.sparsity.traversalOrder) != list(range(len(t.shape)))
                or any(d.format != schema.DimensionType.DENSE for d in dims[:-1])
                or dims[-1].format != schema.DimensionType.SPARSE_CSR):
            raise ValueError(f"{tflite.name}: unsupported sparsity in {t.name}")
        dtype = {schema.TensorType.FLOAT16: np.float16, schema.TensorType.FLOAT32: np.float32}[t.type]
        buffer = model.buffers[t.buffer]
        values = np.frombuffer(bytes(buffer.data), dtype)
        starts, cols = dims[-1].arraySegments.values, dims[-1].arrayIndices.values
        dense = np.zeros((int(np.prod(t.shape[:-1])), t.shape[-1]), dtype)
        for row in range(len(dense)):
            dense[row, cols[starts[row]:starts[row + 1]]] = values[starts[row]:starts[row + 1]]
        buffer.data = np.frombuffer(dense.tobytes(), np.uint8)
        t.sparsity = None
    # DENSIFY(x) is now x: point its readers at x.
    densify_op = {i for i, c in enumerate(model.operatorCodes)
                  if c.builtinCode == schema.BuiltinOperator.DENSIFY}
    alias = {op.outputs[0]: op.inputs[0] for op in graph.operators if op.opcodeIndex in densify_op}
    graph.operators = [op for op in graph.operators if op.opcodeIndex not in densify_op]
    for op in graph.operators:
        op.inputs = [alias.get(i, i) for i in op.inputs]
    graph.outputs = [alias.get(i, i) for i in graph.outputs]
    builder = flatbuffers.Builder(0)
    builder.Finish(model.Pack(builder), file_identifier=b"TFL3")
    out = tflite.with_name(tflite.stem + "_dense.tflite")
    out.write_bytes(builder.Output())
    return out


def make_batch_dynamic(path: Path) -> None:
    """Inputs' and outputs' batch axis -> dynamic, and each constant Reshape to
    batch 1 -> to the input's batch (0 copies that axis). The batched check in
    main() catches a Reshape whose leading 1 is not the batch."""
    model = onnx.load(path)
    for v in (*model.graph.input, *model.graph.output):
        v.type.tensor_type.shape.dim[0].dim_param = "batch"
    consts = {t.name: t for t in model.graph.initializer}
    for node in model.graph.node:
        if node.op_type == "Reshape" and node.input[1] in consts:
            shape = numpy_helper.to_array(consts[node.input[1]]).copy()
            if shape[0] == 1:
                shape[0] = 0
                consts[node.input[1]].CopyFrom(numpy_helper.from_array(shape, node.input[1]))
    onnx.save(model, path)


def check_inputs(images: list[Path], size: int, low: float, high: float) -> list[np.ndarray]:
    """N_RANDOM noise images, plus each photo whole and in halves; RGB in [low, high]."""
    rng = np.random.default_rng(0)
    out = [rng.random((1, size, size, 3), dtype=np.float32) for _ in range(N_RANDOM)]
    for path in images:
        rgb = tf.io.decode_jpeg(path.read_bytes())
        half = rgb.shape[1] // 2
        for part in (rgb, rgb[:, :half], rgb[:, half:]):
            out.append(tf.image.resize(part[None], (size, size)).numpy() / 255)
    return [x * (high - low) + low for x in out]


def max_diffs(tflite: Path, onnx_path: Path, images: list[Path],
              input_range: tuple[float, float], batched: bool) -> dict[str, float]:
    """Largest |ONNX Runtime - TFLite| per output over all test inputs, run one
    by one and, if batched, all in one batch."""
    interp = tf.lite.Interpreter(model_path=str(tflite))
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    xs = check_inputs(images, inp["shape"][1], *input_range)
    expected = {}
    for x in xs:
        interp.set_tensor(inp["index"], x)
        interp.invoke()
        for t in interp.get_output_details():
            expected.setdefault(t["name"], []).append(interp.get_tensor(t["index"]))
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    name, names = sess.get_inputs()[0].name, [o.name for o in sess.get_outputs()]
    runs = [[np.concatenate(o) for o in zip(*(sess.run(None, {name: x}) for x in xs))]]
    if batched:
        runs.append(sess.run(None, {name: np.concatenate(xs)}))
    return {k: max(float(np.abs(run[names.index(k)] - np.concatenate(v)).max()) for run in runs)
            for k, v in expected.items()}


def main() -> int:
    for task in set(TASKS.values()):
        if not task.is_file():
            print(f"error: {task} not found, run get_models.py first", file=sys.stderr)
            return 1
    with tempfile.TemporaryDirectory() as tmp:
        # Real photos too: they produce larger errors than noise.
        photos = {**TEST_IMAGES, **POSE_IMAGES}
        images = [MODELS_DIR / name for name in photos]
        for path in images:
            fetch(IMAGE_URL + path.name, path, photos[path.name])
        for name, tolerance in TOLERANCE.items():
            with zipfile.ZipFile(TASKS[name]) as task:
                tflite = Path(task.extract(f"{name}.tflite", tmp))
            onnx_path = MODELS_DIR / f"{name}.onnx"
            tf2onnx.convert.from_tflite(str(densify(tflite)), opset=OPSET,
                                        output_path=str(onnx_path))
            if name in BATCHED:
                make_batch_dynamic(onnx_path)
            onnx.checker.check_model(onnx_path)
            # Against the original, so the check covers densify too.
            diffs = max_diffs(tflite, onnx_path, images, INPUT_RANGE.get(name, (0.0, 1.0)),
                              name in BATCHED)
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
