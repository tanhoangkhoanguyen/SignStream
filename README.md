# SignStream

Real-time hand-sign recognition (Jujutsu Kaisen domain expansions and summons) built as a
C++ inference pipeline. An offline ETL turns videos into normalized hand-landmark
tensors using multithreaded decode and batched ONNX Runtime inference, benchmarked
against a Python/MediaPipe baseline. A PyTorch per-frame MLP is trained on those
tensors and exported to ONNX. A low-latency C++ app then runs the same hand models and
normalization on webcam frames (the C++ normalization is checked against the Python
one on golden data), so training and serving share one preprocessing definition.

On 150 recorded takes (90,000 frames, one laptop CPU), the C++ extractor is 2.2x
faster than the Python/MediaPipe flow (755 s vs 1637 s, median). The gain comes
from running 6 takes in parallel: per frame, the hand models cost no less than in
Python. The model trained on its landmarks scores 89.8% vs 88.3% on raw test
frames ([bench/parity.md](bench/parity.md)) and 98.7% on cleaned ones
([bench/models.md](bench/models.md)). The realtime app takes 19.7 ms p50 / 30.5 ms
p99 from captured frame to display ([bench/realtime.md](bench/realtime.md)). One
person, one setting: see the limits in [bench/models.md](bench/models.md).

## Architecture

```mermaid
flowchart LR
    subgraph offline["Offline (ETL + training)"]
        rec["record<br/>HuffYUV takes"] --> man["manifest<br/>split by take"]
        man --> ext["C++ extract<br/>6 workers, prefetched decode,<br/>palm + landmark ONNX"]
        ext --> sh["landmark shards<br/>(T, 2, 21, 4)"]
        sh --> tr["PyTorch MLP<br/>normalize -> 170 features<br/>CV, final, tau"]
        tr --> onnx["classifier.onnx<br/>labels + tau"]
    end
    subgraph online["Online (C++ realtime)"]
        cam["camera thread<br/>newest frame only"] --> pl["players: pose detector<br/>+ hand tracking (palm + landmark ONNX)"]
        pl --> nf["normalize<br/>(same spec as training)"]
        nf --> cls["classifier"]
        cls --> act["activation (tau)<br/>+ combos"]
        act --> ov["overlay / clip"]
    end
    onnx --> cls
```

Specs both sides follow: [docs/FORMAT.md](docs/FORMAT.md) (landmarks, normalization),
[docs/MODELS.md](docs/MODELS.md) (hand models), [docs/TRAINING.md](docs/TRAINING.md)
(classifier, activation).

## Layout

| Path                             | Contents                                          |
|----------------------------------|---------------------------------------------------|
| `include/signstream/`, `src/`    | C++ library: `io/` (video, shards), `vision/` (hand models, tracking), `pipeline/` (extract, normalize) |
| `tests/`                         | C++ unit tests, same folders as `src/`            |
| `apps/`                          | C++ executables (extract, track, realtime)        |
| `tools/`                         | C++ setup checks (hello_cv, hello_ort)            |
| `python/signstream/`             | Python package: `data/` (record, manifest), `hands/` (models, ONNX pipeline), `etl/` (extract, features), `train/`, `bench/` (latency stats, `run_all`) |
| `python/tests/`                  | Python tests, same folders as the package; `golden/` holds C++ parity data |
| `bench/`                         | Benchmark results                                 |
| `data/`                          | Local datasets (not versioned)                    |
| `models/`                        | Local ONNX models (not versioned)                 |
| `docs/`                          | Specs shared by Python and C++                    |

## Python setup

Requires [uv](https://docs.astral.sh/uv/getting-started/installation/). uv downloads
Python 3.12 (pinned in `.python-version`) if it is not installed.

```sh
uv venv
uv pip install -r requirements.txt -e .   # pinned deps + the signstream package (editable)
uv run python -m signstream.hands.get_models   # MediaPipe hand model + test photos -> models/
uv run pytest
```

Run Python through `uv run` from the repo root so the project `.venv` is used,
not whatever `python` is first on `PATH`. Modules run as `python -m signstream...`.

On Windows, if `torch.onnx.export` crashes with `UnicodeEncodeError`, set
`PYTHONUTF8=1`.

## C++ build

Requirements (Windows):
- Visual Studio 2026 Build Tools with the "Desktop development with C++" workload
- CMake 3.25+
- [vcpkg](https://learn.microsoft.com/vcpkg/get_started/get-started), with
  `VCPKG_ROOT` set to its folder

```powershell
git clone https://github.com/microsoft/vcpkg.git $HOME\vcpkg
& $HOME\vcpkg\bootstrap-vcpkg.bat -disableMetrics
setx VCPKG_ROOT $HOME\vcpkg   # then open a new terminal

cmake --preset default         # first run builds OpenCV + ffmpeg (slow)
cmake --build --preset release
ctest --preset release         # C++ unit tests (GoogleTest)
```

Binaries land in `build\Release\`, with required DLLs copied next to them.

`realtime.exe` and the classifier tests need `models/classifier.onnx`, made by the
training steps below from your own recorded takes (data and models are not
versioned); without it those tests are skipped.

```powershell
.\build\Release\hello_cv.exe data\sample.mp4   # prints resolution, fps, frame counts
.\build\Release\hello_cv.exe --camera          # shows one webcam frame
.\build\Release\track.exe --camera 30          # tracks hands live for 30 s (needs models/)
.\build\Release\extract.exe                    # data/manifest.csv -> data/landmarks/ shards
.\build\Release\realtime.exe                   # live overlay (webcam 0, or a video path); q quits
.\build\Release\realtime.exe --log <video>     # measuring: latency and player logs in data\latency
uv run python -m signstream.bench.latency data\latency\<time>.csv   # p50/p99 per stage of that run
```

The C++ extractor runs MediaPipe's hand models as ONNX, converted from the same
`hand_landmarker.task` the Python extractor uses (needs TensorFlow, so it runs in
a throwaway env; see [docs/MODELS.md](docs/MODELS.md)):

```sh
uv run --isolated --no-project --directory python --python 3.12 --with tf2onnx==1.17.0 \
    --with tensorflow-cpu==2.21.0 --with onnxruntime==1.31.0 python -m signstream.hands.convert_models
```

## Recording takes

Follow [data/PROTOCOL.md](data/PROTOCOL.md). One label per run:

```sh
uv run python -m signstream.data.record --label nue --seconds N
```

| Key       | Action                                           |
|-----------|--------------------------------------------------|
| `Space`   | 10 s countdown to form the sign, then record N s |
| `D`       | Delete the last take from this run               |
| `Q`/`Esc` | Quit                                             |

Takes go to `data/raw/self/<label>/<idx>.mkv` (lossless HuffYUV,
local only). Re-running continues the numbering and never overwrites. A take
below 28 fps is dropped (usually too little light).

## Training

See [docs/TRAINING.md](docs/TRAINING.md); results in [bench/models.md](bench/models.md).
Each step writes to `runs/<name>/` (local only):

```sh
uv run python -m signstream.train.cv --name <run>      # 4-fold CV by take x 3 seeds; never loads test
uv run python -m signstream.train.final --name <run>   # final model (train, early stop on val), test once
uv run python -m signstream.train.tau --name <run>     # activation tau on val streams, test once
uv run python -m signstream.train.export --name <run>  # -> models/classifier.onnx with tau, parity checked
uv run python -m signstream.train.swap_rate            # hand-slot swaps per label and split
```

## Results

One laptop, CPU only ([bench/HARDWARE.md](bench/HARDWARE.md): Intel Core 7 150U,
2 performance + 8 efficiency cores), AC power, idle. One person, 150 takes of
20 s (13 labels), split by take.

**ETL, 150 takes (90,000 frames)** ([bench/parity.md](bench/parity.md)):

| Flow | Wall (median) | Per frame | Speedup |
|---|---|---|---|
| Python: MediaPipe, one process | 1637 s | 18.2 ms | 1x |
| C++: 6 workers x 2 ONNX Runtime threads, prefetched decode | 755 s (3 runs) | 8.4 ms | **2.2x** |

The speedup comes only from running 6 takes at once: per frame, a C++ worker's
hand models take 47 ms against Python's 17 ms, the workers sharing the cores.
The two flows agree on hand presence in 93.8% of frames, mean landmark error
1.3 px.

**Classifier** (`mlp_v2`, [bench/models.md](bench/models.md)):

| Measure | Result |
|---|---|
| Cross-validation, 4 folds by take x 3 seeds | 99.13% ± 0.90% |
| Test, cleaned frames | 98.72% (idle precision 1.000) |
| Test, raw frames (no hands = idle, as in realtime) | 89.77% |
| Trained on Python landmarks instead, test raw / cleaned | 88.25% / 98.60% |
| Activation on spliced test streams, τ 0.9 | Levenshtein 0.856, reaction p50 0.30 s |

**Realtime**, 13 test takes replayed at 30 fps, 3 rounds
([bench/realtime.md](bench/realtime.md)): captured frame to display 19.7 ms p50,
30.5 ms p99; 0.5% of frames dropped.

Limits: one person in one setting, so the test cannot show how it does with
other people, lighting or distance; live webcam runs are the real check.
On raw frames the weak spot is the hand detector missing one of two overlapping
hands (divine_dogs raw recall 0.47).

## Benchmarks

One command reruns the numbers above (needs the Release build and a trained
run; ~1.5 h on an idle laptop: AC power, other apps closed, sleep and screen
off disabled, since the first step opens the realtime window):

```sh
uv run python -m signstream.bench.run_all   # --latency-rounds 3 --cpp-runs 3 --python-runs 1 --model mlp_v2
```

| Step, in order | Output | Recorded in |
|---|---|---|
| Realtime latency, first test take of each label replayed at 30 fps, median of rounds | `latency.json` | [bench/realtime.md](bench/realtime.md) |
| ETL speed, C++ vs Python, runs alternated, median | `bench/results.csv` (issue 38) | [bench/parity.md](bench/parity.md) |
| Landmark parity of the two flows | printed | [bench/parity.md](bench/parity.md) |
| Model config trained on each flow's landmarks, test raw and clean | `accuracy.json` | [bench/parity.md](bench/parity.md) |
| Time per stage, first take of each label | `bench/results.csv` (issue 44) | [bench/parity.md](bench/parity.md) |

JSON files and landmarks go to `data/bench/<time>/` (local only). One-off
experiments (thread counts, INT8, refresh calls) stay in their bench pages.
Speed and latency need an idle machine: runs on a busy laptop measured the
speedup at 4x and latency at ~50 ms.

## References

- Boháček & Hrúz, [Sign Pose-based Transformer for Word-level Sign Language Recognition](https://openaccess.thecvf.com/content/WACV2022W/HADCV/html/Bohacek_Sign_Pose-Based_Transformer_for_Word-Level_Sign_Language_Recognition_WACVW_2022_paper.html), WACV Workshops 2022
- Köpüklü et al., [Real-time Hand Gesture Detection and Classification Using CNNs](https://arxiv.org/abs/1901.10323), FG 2019
