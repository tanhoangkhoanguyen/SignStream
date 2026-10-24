#pragma once

#include <array>
#include <filesystem>
#include <span>
#include <vector>

#include <opencv2/core/mat.hpp>

#include "signstream/vision/crop.h"
#include "signstream/vision/onnx_model.h"

namespace signstream {

inline constexpr int kDetectorSize = 192;  // input side (docs/MODELS.md)

// Anchor center in [0, 1] of the detector input. Anchor size is fixed at 1.
struct Anchor {
    float x, y;
};

// The detector's 2016 SSD anchors, in its output order. Fixed by the model:
// make them once.
std::vector<Anchor> ssd_anchors();

inline constexpr int kPalmKeypoints = 7;  // 0 = wrist center, 2 = middle finger MCP

// A detected palm in frame pixels.
struct Palm {
    std::array<float, 4> box;                         // xmin, ymin, xmax, ymax
    std::array<float, 2 * kPalmKeypoints> keypoints;  // x, y per keypoint
    float score;
};

// Detector outputs -> palms scoring at least min_score with a non-negative box
// size, in anchor order (python/signstream/hands/hands_onnx.py: decode_palms, then to_image).
// rect is the letterbox PalmDetector::run returns: it maps the detector input
// back to frame pixels. Replaces out's contents. Throws std::invalid_argument
// unless the outputs hold one row per anchor.
void decode_palms(std::span<const float> raw_boxes, std::span<const float> raw_scores,
                  std::span<const Anchor> anchors, const RotatedRect& rect, float min_score,
                  std::vector<Palm>& out);

// IoU of two xmin, ymin, xmax, ymax boxes; 0 if the union has no area.
float iou(const std::array<float, 4>& a, const std::array<float, 4>& b);

// MediaPipe's weighted NMS, in place (python/signstream/hands/hands_onnx.py, weighted_nms): best
// score first, each output is the score-weighted mean of the palms overlapping
// it by IoU > 0.3, with the best score. Stops after max_palms outputs.
void weighted_nms(std::vector<Palm>& palms, std::size_t max_palms);

// MediaPipe's palm detector on whole frames (python/signstream/hands/hands_onnx.py, palm_rois).
class PalmDetector {
public:
    // threads as OnnxModel. Throws as OnnxModel, or std::runtime_error if the
    // model's input is not 192x192x3.
    explicit PalmDetector(const std::filesystem::path& model, int threads = 0);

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
