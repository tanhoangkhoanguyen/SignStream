#pragma once

#include <string>
#include <vector>

#include "core/hand_tracker.h"
#include "core/stage_times.h"

namespace signstream {

// One take -> raw frames (docs/FORMAT.md): every stride-th frame decoded, hands
// tracked from the take's first frame (the tracker is reset), put in slots.
// Replaces out with (T, 2, 21, 4) float32, C order. Decodes on a second thread
// (PrefetchDecoder). If times is given, adds the decode (waiting for frames),
// palm and landmark stages' time to it. Throws as Decoder.
void extract_take(const std::string& path, int stride, HandTracker& tracker,
                  std::vector<float>& out, StageTimes* times = nullptr);

}  // namespace signstream
