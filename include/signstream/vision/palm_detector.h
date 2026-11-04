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

// SSD decoding, shared with the pose detector: anchors, decoding, weighted NMS.

// Anchor center in [0, 1] of the detector input. Anchor size is fixed at 1.
struct Anchor {
    float x, y;
};

// SSD anchors of a size x size input, in the detector's output order: 2 per
// cell and layer, consecutive layers with the same stride share a grid. Fixed
// by the model: make them once.
std::vector<Anchor> ssd_anchors(int size, std::span<const int> strides);

// The palm detector's 2016 anchors.
std::vector<Anchor> ssd_anchors();

inline constexpr int kPalmKeypoints = 7;  // 0 = wrist center, 2 = middle finger MCP
inline constexpr std::size_t kPalmAnchors = 2016;

// A detection in frame pixels with K keypoints.
template <int K>
struct Detection {
    std::array<float, 4> box;             // xmin, ymin, xmax, ymax
    std::array<float, 2 * K> keypoints;  // x, y per keypoint
    float score;
};

using Palm = Detection<kPalmKeypoints>;

// Detector outputs -> detections scoring at least min_score with a non-negative
// box size, in anchor order (python/signstream/hands/hands_onnx.py: decode_palms, then
// to_image). Raw offsets are in input pixels (scale = input side). rect is the
// letterbox the detector's run returns: it maps the input back to frame
// pixels. Replaces out's contents. Throws std::invalid_argument unless the
// outputs hold one row (box + K keypoints) per anchor.
template <int K>
void decode_detections(std::span<const float> raw_boxes, std::span<const float> raw_scores,
                       std::span<const Anchor> anchors, const RotatedRect& rect, float scale,
                       float min_score, std::vector<Detection<K>>& out);

inline void decode_palms(std::span<const float> raw_boxes, std::span<const float> raw_scores,
                         std::span<const Anchor> anchors, const RotatedRect& rect, float min_score,
                         std::vector<Palm>& out) {
    decode_detections(raw_boxes, raw_scores, anchors, rect, kDetectorSize, min_score, out);
}

// IoU of two xmin, ymin, xmax, ymax boxes; 0 if the union has no area.
float iou(const std::array<float, 4>& a, const std::array<float, 4>& b);

// MediaPipe's weighted NMS, in place (python/signstream/hands/hands_onnx.py, weighted_nms): best
// score first, each output is the score-weighted mean of the detections
// overlapping it by IoU > max_iou, with the best score. Stops after max_out outputs.
template <int K>
void weighted_nms(std::vector<Detection<K>>& dets, std::size_t max_out, float max_iou);

// The palm detector's NMS: IoU > 0.3 (NonMaxSuppressionCalculator, min_suppression_threshold).
inline void weighted_nms(std::vector<Palm>& palms, std::size_t max_palms) {
    weighted_nms(palms, max_palms, 0.3f);
}

// MediaPipe's palm detector on whole frames (python/signstream/hands/hands_onnx.py, palm_rois)
// or on batched crops.
class PalmDetector {
public:
    // threads and max_batch as OnnxModel. Throws as OnnxModel, or
    // std::runtime_error if the model's input is not 192x192x3.
    explicit PalmDetector(const std::filesystem::path& model, int threads = 0,
                          std::size_t max_batch = 1);

    // BGR frame letterboxed into the model input, then run. Returns the
    // letterbox, which maps the outputs back to the frame.
    RotatedRect run(const cv::Mat& bgr);
    // Each of crops (unrotated, at most max_batch) of a BGR frame, in one
    // batch. Crop k's outputs map back to the frame with crops[k].
    void run(const cv::Mat& bgr, std::span<const RotatedRect> crops);

    std::span<const float> input() { return model_.input(); }
    // Per anchor of the last run's input k (k < its batch): box + 7 keypoints
    // (2016 x 18), score logit (2016).
    std::span<const float> raw_boxes(std::size_t k = 0) const {
        return model_.output(0).subspan(k * kPalmAnchors * kRow, kPalmAnchors * kRow);
    }
    std::span<const float> raw_scores(std::size_t k = 0) const {
        return model_.output(1).subspan(k * kPalmAnchors, kPalmAnchors);
    }

private:
    static constexpr std::size_t kRow = 4 + 2 * kPalmKeypoints;
    OnnxModel model_;
};

}  // namespace signstream
