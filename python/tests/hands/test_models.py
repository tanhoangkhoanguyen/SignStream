"""The converted hand models load in ONNX Runtime with the I/O in docs/MODELS.md."""

import numpy as np
import onnxruntime as ort
import pytest

from signstream.hands.get_models import MODELS_DIR


@pytest.mark.parametrize("name, inputs, outputs", [
    ("hand_detector", {"input_1": [1, 192, 192, 3]},
     {"Identity": [1, 2016, 18], "Identity_1": [1, 2016, 1]}),
    ("hand_landmarks_detector", {"input_1": [1, 224, 224, 3]},
     {"Identity": [1, 63], "Identity_1": [1, 1], "Identity_2": [1, 1], "Identity_3": [1, 63]}),
])
def test_model_io(name, inputs, outputs):
    path = MODELS_DIR / f"{name}.onnx"
    if not path.is_file():
        pytest.skip("run signstream.hands.convert_models (README)")
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    assert {i.name: i.shape for i in sess.get_inputs()} == inputs
    assert {o.name: o.shape for o in sess.get_outputs()} == outputs
    assert {t.type for t in (*sess.get_inputs(), *sess.get_outputs())} == {"tensor(float)"}
    feed = {k: np.zeros(shape, np.float32) for k, shape in inputs.items()}
    for out, shape in zip(sess.run(None, feed), outputs.values()):
        assert out.shape == tuple(shape) and np.isfinite(out).all()
