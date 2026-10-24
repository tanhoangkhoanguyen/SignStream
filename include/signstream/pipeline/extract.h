#pragma once

#include <filesystem>
#include <functional>
#include <span>
#include <string>
#include <vector>

#include "signstream/vision/hand_tracker.h"
#include "signstream/stage_times.h"

namespace signstream {

// One take -> raw frames (docs/FORMAT.md): every stride-th frame decoded, hands
// tracked from the take's first frame (the tracker is reset), put in slots.
// Replaces out with (T, 2, 21, 4) float32, C order. Decodes on a second thread
// (PrefetchDecoder). If times is given, adds the decode (waiting for frames),
// palm and landmark stages' time to it. Throws as Decoder.
void extract_take(const std::string& path, int stride, HandTracker& tracker,
                  std::vector<float>& out, StageTimes* times = nullptr);

// A manifest take: its take_id and video path.
struct Take {
    std::string id, path;
};

// ORT threads per model in each worker: several takes on few threads each use
// the cores better than one take on all (bench/results.csv, #28).
inline constexpr int kWorkerThreads = 2;

// Takes extracted at once: one per kWorkerThreads hardware threads, at least 1.
int worker_count();

// extract_take on every take, by worker_count() threads, each with its own
// HandTracker from models_dir. done(take, frames) runs once per take, in
// finishing order, one call at a time. If times is given, adds every worker's
// stage times to it. A worker's exception stops the others after their current
// take, then is rethrown.
void extract_takes(std::span<const Take> takes, int stride, const std::filesystem::path& models_dir,
                   const std::function<void(const Take&, const std::vector<float>&)>& done,
                   StageTimes* times = nullptr);

}  // namespace signstream
