#include "signstream/vision/pose_detector.h"

#include <stdexcept>

#include <opencv2/core.hpp>

namespace signstream {

namespace {

// pose_detector_graph.cc: 28x28 x 2, 14x14 x 2, then 7x7 x 6 = 2254 anchors.
constexpr int kStrides[] = {8, 16, 32, 32, 32};

}  // namespace

PoseDetector::PoseDetector(const std::filesystem::path& model, int threads)
    : model_(model, threads), anchors_(ssd_anchors(kPoseSize, kStrides)) {
    if (model_.input().size() != kPoseSize * kPoseSize * 3 || model_.output_count() != 2) {
        throw std::runtime_error("not the pose detector: " + model.string());
    }
}

void PoseDetector::detect(const cv::Mat& bgr, std::vector<Person>& out) {
    constexpr float kMinScore = 0.5f;  // min_detection_confidence default
    constexpr float kMaxIou = 0.5f;    // min_suppression_threshold default
    const RotatedRect rect = letterbox(bgr.cols, bgr.rows);
    // Input in [-1, 1] (model metadata); the black border becomes -1.
    crop(bgr, rect, kPoseSize, cv::BORDER_CONSTANT, model_.input());
    for (float& v : model_.input()) {
        v = v * 2 - 1;
    }
    model_.run();
    decode_detections(model_.output(0), model_.output(1), anchors_, rect, kPoseSize, kMinScore, out);
    weighted_nms(out, out.size(), kMaxIou);
}

}  // namespace signstream
