# SignStream

Real-time hand-sign recognition (Naruto/JJK hand seals and an ASL subset) built as a
C++ inference pipeline. An offline ETL turns videos into normalized hand-landmark
tensors using multithreaded decode and batched ONNX Runtime inference, benchmarked
against a Python/MediaPipe baseline. A PyTorch sequence model is trained on those
tensors and exported to ONNX. A low-latency C++ app then runs the same normalization
code on webcam frames, so training and serving share one preprocessing path.

## Layout

| Path      | Contents                                 |
|-----------|------------------------------------------|
| `core/`   | Shared C++ library (normalize, inference) |
| `apps/`   | C++ executables (extract, realtime)      |
| `python/` | Baseline ETL and training                |
| `bench/`  | Benchmark scripts and results            |
| `data/`   | Local datasets (not versioned)           |
| `models/` | Local ONNX models (not versioned)        |

## Python setup

Requires [uv](https://docs.astral.sh/uv/getting-started/installation/). uv downloads
Python 3.12 (pinned in `.python-version`) if it is not installed.

```sh
uv venv
uv pip install -r requirements.txt
uv run pytest
```

Run Python through `uv run` so the project `.venv` is used, not whatever `python`
is first on `PATH`.

On Windows, if `torch.onnx.export` crashes with `UnicodeEncodeError`, set
`PYTHONUTF8=1`.
