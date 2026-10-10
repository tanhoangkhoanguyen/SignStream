"""C++ ONNX Runtime (hello_ort) vs Python onnxruntime on the same model/input.

Needs the C++ build (cmake --build --preset release); skipped otherwise.
Set HELLO_ORT to test a binary at another path.
"""

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parents[2]
EXE = Path(os.environ.get("HELLO_ORT", ROOT / "build" / "Release" / "hello_ort.exe"))

pytestmark = pytest.mark.skipif(not EXE.exists(), reason=f"{EXE} not built")

# onnx 1.23 writes IR 14 by default; onnxruntime 1.31 reads at most IR 13.
IR_VERSION = 10
OPSET = 17


def _make_model(path, in_shape, out_dim, seed=0):
    """Gemm + Tanh: every output is non-trivial (Relu would zero most)."""
    rng = np.random.default_rng(seed)
    w = rng.standard_normal((in_shape[1], out_dim)).astype(np.float32)
    b = rng.standard_normal(out_dim).astype(np.float32)
    graph = helper.make_graph(
        [helper.make_node("Gemm", ["x", "w", "b"], ["h"]), helper.make_node("Tanh", ["h"], ["y"])],
        "hello",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, list(in_shape))],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [in_shape[0], out_dim])],
        [numpy_helper.from_array(w, "w"), numpy_helper.from_array(b, "b")],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", OPSET)], ir_version=IR_VERSION
    )
    onnx.checker.check_model(model)
    onnx.save(model, path)


def _run(exe, *args):
    return subprocess.run([str(exe), *map(str, args)], capture_output=True, text=True)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_matches_python_onnxruntime(tmp_path, seed):
    model, x_bin, y_bin = tmp_path / "m.onnx", tmp_path / "x.bin", tmp_path / "y.bin"
    _make_model(model, (4, 16), 8, seed)
    x = np.random.default_rng(100 + seed).standard_normal((4, 16)).astype(np.float32)
    x.tofile(x_bin)

    proc = _run(EXE, model, x_bin, y_bin)
    assert proc.returncode == 0, proc.stderr

    sess = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    expected = sess.run(None, {"x": x})[0]
    actual = np.fromfile(y_bin, np.float32)
    assert actual.size == expected.size
    np.testing.assert_allclose(actual.reshape(expected.shape), expected, rtol=0, atol=1e-5)


def test_rejects_wrong_input_size(tmp_path):
    model, x_bin = tmp_path / "m.onnx", tmp_path / "x.bin"
    _make_model(model, (1, 8), 4)
    np.zeros(5, np.float32).tofile(x_bin)

    proc = _run(EXE, model, x_bin, tmp_path / "y.bin")
    assert proc.returncode == 1
    assert "model expects 8" in proc.stderr


def test_ort_dll_is_next_to_binary():
    # Without it Windows silently loads the older System32 onnxruntime.dll.
    assert (EXE.parent / "onnxruntime.dll").exists()


def test_fails_loudly_without_bundled_dll(tmp_path):
    lonely = tmp_path / EXE.name
    shutil.copy(EXE, lonely)
    model, x_bin = tmp_path / "m.onnx", tmp_path / "x.bin"
    _make_model(model, (1, 8), 4)
    np.zeros(8, np.float32).tofile(x_bin)

    proc = _run(lonely, model, x_bin, tmp_path / "y.bin")
    # Either the System32 DLL loads and the version check fires, or no DLL is
    # found and the process cannot start. Both must be a non-zero exit.
    assert proc.returncode != 0
