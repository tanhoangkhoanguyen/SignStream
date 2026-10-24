#pragma once

#include <filesystem>

#include <opencv2/core/mat.hpp>

#include "signstream/vision/crop.h"
#include "signstream/vision/onnx_model.h"
#include "signstream/vision/slots.h"

namespace signstream {

inline constexpr int kLandmarkSize = 224;  // input side (docs/MODELS.md)

// MediaPipe's hand landmark model on a hand ROI
// (python/signstream/hands/hands_onnx.py, hand_landmarks).
class LandmarkDetector {
public:
    // threads as OnnxModel. Throws as OnnxModel, or std::runtime_error unless
    // the model takes a 224x224x3 crop and gives 21 landmarks first.
    explicit LandmarkDetector(const std::filesystem::path& model, int threads = 0);

    // Crops roi from the BGR frame and runs the model: 21 landmarks in frame
    // pixels into out.points (z scaled like x, docs/FORMAT.md), out.right =
    // P(right hand) > 0.5. Returns the hand presence score.
    float run(const cv::Mat& bgr, const RotatedRect& roi, DetectedHand& out);

private:
    OnnxModel model_;
};

}  // namespace signstream
