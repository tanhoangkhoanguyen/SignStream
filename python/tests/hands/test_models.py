"""The converted hand models load in ONNX Runtime with the I/O in docs/MODELS.md."""

import numpy as np
import onnxruntime as ort
import pytest

from signstream.hands.get_models import MODELS_DIR


B = "batch"  # dynamic: one crop per person (#67)


@pytest.mark.parametrize("name, inputs, outputs", [
    ("hand_detector", {"input_1": [B, 192, 192, 3]},
     {"Identity": [B, 2016, 18], "Identity_1": [B, 2016, 1]}),
    ("hand_landmarks_detector", {"input_1": [B, 224, 224, 3]},
     {"Identity": [B, 63], "Identity_1": [B, 1], "Identity_2": [B, 1], "Identity_3": [B, 63]}),
])
def test_model_io(name, inputs, outputs):
    path = MODELS_DIR / f"{name}.onnx"
    if not path.is_file():
        pytest.skip("run signstream.hands.convert_models (README)")
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    assert {i.name: i.shape for i in sess.get_inputs()} == inputs
    assert {o.name: o.shape for o in sess.get_outputs()} == outputs
    assert {t.type for t in (*sess.get_inputs(), *sess.get_outputs())} == {"tensor(float)"}
    feed = {k: np.zeros([2, *shape[1:]], np.float32) for k, shape in inputs.items()}
    for out, shape in zip(sess.run(None, feed), outputs.values()):
        assert out.shape == (2, *shape[1:]) and np.isfinite(out).all()
