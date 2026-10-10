# Benchmark Hardware

All benchmark numbers in this repo were measured on this machine unless stated otherwise.

| Component | Spec |
|-----------|------|
| Machine   | Dell Inspiron 16 5640 (laptop) |
| CPU       | Intel Core 7 150U, 10 cores (2P + 8E), 12 threads, 1.8 GHz base |
| RAM       | 24 GB |
| GPU       | Intel Graphics (integrated), no NVIDIA GPU |
| Disk      | Samsung BM9C1 1 TB NVMe SSD |
| OS        | Windows 11 Home (build 26200) |

## Execution provider decision

**CPU execution provider.** There is no NVIDIA GPU, so CUDA EP is not an option.
Consequences:
- Use the ONNX Runtime CPU build.
- Quantize the landmark model to INT8 rather than FP16.
- Threading matters: performance cores (2P) and efficiency cores (8E) differ in speed, so results depend on thread count and placement. Always record the thread count.

## Benchmark conditions

Laptop clocks vary with power state. When benchmarking:
- Plug the laptop in and use the "Best performance" power mode.
- Close heavy background apps.
- Run one warm-up pass, then report the median of at least 3 runs.
