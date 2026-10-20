#include "core/palm_detector.h"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <stdexcept>

#include <opencv2/core.hpp>

namespace signstream {

std::vector<Anchor> ssd_anchors() {
    // SsdAnchorsCalculator options from hand_detector_graph.cc: 2 anchors per
    // cell and layer (aspect ratio 1 + interpolated scale). Consecutive layers
    // with the same stride share a grid: 24x24 x 2, then 12x12 x 6 anchors.
    constexpr int kStrides[] = {8, 16, 16, 16};
    constexpr std::size_t kLayers = std::size(kStrides);
    std::vector<Anchor> out;
    for (std::size_t first = 0, last = 0; first < kLayers; first = last) {
        while (last < kLayers && kStrides[last] == kStrides[first]) {
            ++last;
        }
        const int n = (kDetectorSize + kStrides[first] - 1) / kStrides[first];
        const auto per_cell = 2 * (last - first);
        for (int y = 0; y < n; ++y) {
            for (int x = 0; x < n; ++x) {
                out.insert(out.end(), per_cell, {(x + 0.5f) / n, (y + 0.5f) / n});
            }
        }
    }
    return out;
}

void decode_palms(std::span<const float> raw_boxes, std::span<const float> raw_scores,
                  std::span<const Anchor> anchors, const RotatedRect& rect, float min_score,
                  std::vector<Palm>& out) {
    // TensorsToDetectionsCalculator options from hand_detector_graph.cc.
    constexpr float kScale = kDetectorSize;  // raw offsets are in detector input pixels
    constexpr double kScoreClip = 100;       // logits clipped before the sigmoid
    constexpr std::size_t kRow = 4 + 2 * kPalmKeypoints;  // box x, y, w, h, keypoints
    if (raw_scores.size() != anchors.size() || raw_boxes.size() != anchors.size() * kRow) {
        throw std::invalid_argument("detector outputs do not match the anchors");
    }
    // [0, 1] of the detector input -> frame pixels; the letterbox is not rotated.
    const auto to_x = [&](float v) { return rect.cx + (v - 0.5f) * rect.w; };
    const auto to_y = [&](float v) { return rect.cy + (v - 0.5f) * rect.h; };
    out.clear();
    for (std::size_t i = 0; i < anchors.size(); ++i) {
        const float* raw = raw_boxes.data() + i * kRow;
        // double: exp(100) overflows float.
        const double logit = std::clamp<double>(raw_scores[i], -kScoreClip, kScoreClip);
        const double score = 1 / (1 + std::exp(-logit));
        if (score < min_score || raw[2] < 0 || raw[3] < 0) {
            continue;
        }
        const Anchor a = anchors[i];
        const float cx = raw[0] / kScale + a.x, cy = raw[1] / kScale + a.y;  // anchor size 1
        const float half_w = raw[2] / kScale / 2, half_h = raw[3] / kScale / 2;
        Palm& palm = out.emplace_back();
        palm.box = {to_x(cx - half_w), to_y(cy - half_h), to_x(cx + half_w), to_y(cy + half_h)};
        for (std::size_t k = 0; k < palm.keypoints.size(); k += 2) {
            palm.keypoints[k] = to_x(raw[4 + k] / kScale + a.x);
            palm.keypoints[k + 1] = to_y(raw[5 + k] / kScale + a.y);
        }
        palm.score = static_cast<float>(score);
    }
}

PalmDetector::PalmDetector(const std::filesystem::path& model) : model_(model) {
    if (model_.input().size() != kDetectorSize * kDetectorSize * 3 || model_.output_count() != 2) {
        throw std::runtime_error("not the palm detector: " + model.string());
    }
}

RotatedRect PalmDetector::run(const cv::Mat& bgr) {
    const RotatedRect rect = letterbox(bgr.cols, bgr.rows);
    crop(bgr, rect, kDetectorSize, cv::BORDER_CONSTANT, model_.input());
    model_.run();
    return rect;
}

}  // namespace signstream
