#pragma once

#include <cstddef>
#include <filesystem>
#include <span>
#include <vector>

#include <opencv2/core/mat.hpp>

#include "signstream/stage_times.h"
#include "signstream/vision/landmark_detector.h"
#include "signstream/vision/person_palms.h"
#include "signstream/vision/person_tracker.h"

namespace signstream {

// Each player's hands (#67): HandTracker's VIDEO mode per player. Hands found
// in the last frame give this frame's ROIs; a player tracking fewer than
// kNumHands has palms searched in their hand_crop (one batch for all players).
// All ROIs go through the landmark model in one batch.
class PlayerHands {
public:
    // models_dir holds hand_detector.onnx and hand_landmarks_detector.onnx
    // (dynamic batch, docs/MODELS.md). threads as OnnxModel. Throws as
    // PalmDetector and LandmarkDetector.
    explicit PlayerHands(const std::filesystem::path& models_dir, int threads = 0);

    // This BGR frame's hands of each player in people into its found and
    // hands; others get none. If times is given, adds the palm and landmark
    // stages' time to it.
    void track(const cv::Mat& bgr, std::span<TrackedPerson> people, StageTimes* times = nullptr);

    // Frames the palm detector ran on so far.
    std::size_t palm_runs() const { return palm_runs_; }

private:
    PersonPalmDetector palms_;
    LandmarkDetector landmarker_;
    std::vector<Person> poses_;          // per-frame buffers, reused: players searched
    std::vector<std::size_t> searched_;  // their index in people
    std::vector<PersonPalm> found_;
    std::vector<RotatedRect> rois_;      // all players' hand ROIs, one batch
    std::vector<std::size_t> owners_;    // index in people of each ROI
    std::size_t palm_runs_ = 0;
};

}  // namespace signstream
