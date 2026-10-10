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
