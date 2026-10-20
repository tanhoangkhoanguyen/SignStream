#pragma once

#include <filesystem>
#include <span>
#include <vector>

#include <opencv2/core/mat.hpp>

#include "core/crop.h"
#include "core/onnx_model.h"

namespace signstream {

inline constexpr int kDetectorSize = 192;  // input side (docs/MODELS.md)

// Anchor center in [0, 1] of the detector input. Anchor size is fixed at 1.
struct Anchor {
    float x, y;
};

// The detector's 2016 SSD anchors, in its output order. Fixed by the model:
// make them once.
std::vector<Anchor> ssd_anchors();

// MediaPipe's palm detector on whole frames (python/hands_onnx.py, palm_rois).
class PalmDetector {
public:
    // Throws as OnnxModel, or std::runtime_error if the model's input is not 192x192x3.
    explicit PalmDetector(const std::filesystem::path& model);

    // BGR frame letterboxed into the model input, then run. Returns the
    // letterbox, which maps the outputs back to the frame.
    RotatedRect run(const cv::Mat& bgr);

    std::span<const float> input() { return model_.input(); }
    // Per anchor: box + 7 keypoints (2016 x 18), score logit (2016).
    std::span<const float> raw_boxes() const { return model_.output(0); }
    std::span<const float> raw_scores() const { return model_.output(1); }

private:
    OnnxModel model_;
};

}  // namespace signstream
