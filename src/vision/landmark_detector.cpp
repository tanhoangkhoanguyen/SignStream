#include "signstream/vision/landmark_detector.h"

#include <stdexcept>

#include <opencv2/core.hpp>

namespace signstream {

namespace {

constexpr std::size_t kInput = kLandmarkSize * kLandmarkSize * 3;
constexpr std::size_t kPoints = kLandmarks * 3;

}  // namespace

LandmarkDetector::LandmarkDetector(const std::filesystem::path& model, int threads,
                                   std::size_t max_batch)
    : model_(model, threads, max_batch) {
    if (model_.input().size() != max_batch * kInput || model_.output_count() != 4 ||
        model_.output(0).size() != kLandmarks * 3) {
        throw std::runtime_error("not the hand landmark model: " + model.string());
    }
}

float LandmarkDetector::run(const cv::Mat& bgr, const RotatedRect& roi, DetectedHand& out) {
    run(bgr, std::span(&roi, 1));
    return hand(0, roi, out);
}

void LandmarkDetector::run(const cv::Mat& bgr, std::span<const RotatedRect> rois) {
    // hand_landmarks_detector_graph.cc: crop without letterbox, border
    // unspecified = replicate.
    const std::span<float> input = model_.input();
    if (rois.size() * kInput > input.size()) {
        throw std::out_of_range("more ROIs than max_batch");
    }
    for (std::size_t k = 0; k < rois.size(); ++k) {
        crop(bgr, rois[k], kLandmarkSize, cv::BORDER_REPLICATE, input.subspan(k * kInput, kInput));
    }
    model_.run(rois.size());
}

float LandmarkDetector::hand(std::size_t k, const RotatedRect& roi, DetectedHand& out) const {
    constexpr float kZNorm = 0.4f;  // z normalized by 224 and kLandmarksNormalizeZ
    // Crop pixels.
    const std::span<const float> raw = model_.output(0).subspan(k * kPoints, kPoints);
    for (std::size_t i = 0; i < raw.size(); i += 3) {
        const cv::Point2f p = to_image(raw[i] / kLandmarkSize, raw[i + 1] / kLandmarkSize, roi);
        out.points[i] = p.x;
        out.points[i + 1] = p.y;
        out.points[i + 2] = raw[i + 2] / kLandmarkSize / kZNorm * roi.w;  // LandmarkProjection: z like x
    }
    out.right = model_.output(2)[k] > 0.5f;
    return model_.output(1)[k];
}

}  // namespace signstream
