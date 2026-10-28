#pragma once

#include <array>
#include <cstddef>
#include <filesystem>
#include <span>
#include <vector>

#include <opencv2/core/mat.hpp>

#include "signstream/frame.h"
#include "signstream/pipeline/normalize.h"
#include "signstream/stage_times.h"
#include "signstream/vision/hand_tracker.h"

namespace signstream {

// Live frames -> classifier input, through the ETL's core: hands tracked across
// frames, put in slots, normalized (#33).
class FrameFeatures {
public:
    // Throws as HandTracker.
    explicit FrameFeatures(const std::filesystem::path& models_dir);

    // Next BGR frame's features into out. Returns the hands found: with none,
    // out is all zeros and the sign is idle. If times is given, adds the palm
    // and landmark stages' time to it.
    std::size_t run(const cv::Mat& bgr, std::span<float, kFeatures> out, StageTimes* times = nullptr);

    // The last frame's hands in slots, before normalizing (frame pixels).
    std::span<const float, kFrameFloats> raw() const { return raw_; }

private:
    HandTracker tracker_;
    std::vector<DetectedHand> hands_;      // per-frame buffers, reused
    std::array<float, kFrameFloats> raw_;
};

}  // namespace signstream
