#pragma once

#include <cstddef>
#include <filesystem>
#include <vector>

#include <opencv2/core/mat.hpp>

#include "signstream/vision/crop.h"
#include "signstream/vision/landmark_detector.h"
#include "signstream/vision/palm_detector.h"
#include "signstream/vision/slots.h"
#include "signstream/stage_times.h"

namespace signstream {

// Detector settings (docs/FORMAT.md, python/signstream/etl/extract.py DETECTION).
inline constexpr std::size_t kNumHands = 2;
inline constexpr float kMinDetection = 0.5f;  // palm score
inline constexpr float kMinPresence = 0.5f;   // landmark model's hand presence
inline constexpr float kMinTracking = 0.5f;   // IoU above which a tracked hand is a palm's

// MediaPipe's HandLandmarker in VIDEO mode (python/signstream/hands/hands_onnx.py,
// HandPipeline.track): hands found in the last frame give this frame's ROIs, and
// the palm detector runs only while fewer than kNumHands are tracked. Unlike
// MediaPipe, its palms then come first (docs/FORMAT.md).
class HandTracker {
public:
    // models_dir holds hand_detector.onnx and hand_landmarks_detector.onnx.
    // threads: ORT intra-op threads per model, 0 = ORT's default. Throws as
    // PalmDetector and LandmarkDetector.
    explicit HandTracker(const std::filesystem::path& models_dir, int threads = 0);

    // Next frame of a take (BGR): its hands, duplicates dropped, into out (replaced).
    // If times is given, adds the palm and landmark stages' time to it.
    void track(const cv::Mat& bgr, std::vector<DetectedHand>& out, StageTimes* times = nullptr);

    // Forget the tracked hands, before a new take.
    void reset() { tracked_.clear(); }

    // Frames the palm detector ran on so far.
    std::size_t detector_runs() const { return detector_runs_; }

private:
    PalmDetector detector_;
    LandmarkDetector landmarker_;
    std::vector<Anchor> anchors_;  // fixed by the model: made once
    std::vector<Palm> palms_;      // per-frame buffers, reused
    std::vector<RotatedRect> rois_;
    std::vector<RotatedRect> tracked_;  // ROIs from the last frame's hands
    std::size_t detector_runs_ = 0;
};

}  // namespace signstream
