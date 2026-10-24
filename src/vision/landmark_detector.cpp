#include "signstream/vision/landmark_detector.h"

#include <stdexcept>

#include <opencv2/core.hpp>

namespace signstream {

LandmarkDetector::LandmarkDetector(const std::filesystem::path& model, int threads)
    : model_(model, threads) {
    if (model_.input().size() != kLandmarkSize * kLandmarkSize * 3 || model_.output_count() != 4 ||
        model_.output(0).size() != kLandmarks * 3) {
        throw std::runtime_error("not the hand landmark model: " + model.string());
    }
}

float LandmarkDetector::run(const cv::Mat& bgr, const RotatedRect& roi, DetectedHand& out) {
    // hand_landmarks_detector_graph.cc: crop without letterbox, border
    // unspecified = replicate; z normalized by 224 and kLandmarksNormalizeZ.
    constexpr float kZNorm = 0.4f;
    crop(bgr, roi, kLandmarkSize, cv::BORDER_REPLICATE, model_.input());
    model_.run();
    const std::span<const float> raw = model_.output(0);  // crop pixels
    for (std::size_t i = 0; i < raw.size(); i += 3) {
        const cv::Point2f p = to_image(raw[i] / kLandmarkSize, raw[i + 1] / kLandmarkSize, roi);
        out.points[i] = p.x;
        out.points[i + 1] = p.y;
        out.points[i + 2] = raw[i + 2] / kLandmarkSize / kZNorm * roi.w;  // LandmarkProjection: z like x
    }
    out.right = model_.output(2)[0] > 0.5f;
    return model_.output(1)[0];
}

}  // namespace signstream
