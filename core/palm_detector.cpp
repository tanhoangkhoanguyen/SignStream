#include "core/palm_detector.h"

#include <stdexcept>

#include <opencv2/core.hpp>

namespace signstream {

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
