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
    // threads and max_batch as OnnxModel. Throws as OnnxModel, or
    // std::runtime_error unless the model takes a 224x224x3 crop and gives 21
    // landmarks first.
    explicit LandmarkDetector(const std::filesystem::path& model, int threads = 0,
                              std::size_t max_batch = 1);

    // Crops roi from the BGR frame and runs the model: 21 landmarks in frame
    // pixels into out.points (z scaled like x, docs/FORMAT.md), out.right =
    // P(right hand) > 0.5. Returns the hand presence score.
    float run(const cv::Mat& bgr, const RotatedRect& roi, DetectedHand& out);
    // Each of rois (at most max_batch) in one batch; then hand(k, rois[k], ...).
    // Throws std::out_of_range on more than max_batch.
    void run(const cv::Mat& bgr, std::span<const RotatedRect> rois);
    // The last batch run's hand k, of roi, as run on one roi.
    float hand(std::size_t k, const RotatedRect& roi, DetectedHand& out) const;

private:
    OnnxModel model_;
};

}  // namespace signstream
