#include "core/palm_detector.h"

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
