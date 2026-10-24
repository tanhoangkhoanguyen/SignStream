#include "signstream/vision/crop.h"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>

#include <opencv2/imgproc.hpp>

namespace signstream {

RotatedRect letterbox(int width, int height) {
    const auto side = static_cast<float>(std::max(width, height));
    return {width / 2.0f, height / 2.0f, side, side};
}

void crop(const cv::Mat& bgr, const RotatedRect& rect, int size, int border, std::span<float> out) {
    if (bgr.type() != CV_8UC3 || out.size() != static_cast<std::size_t>(size) * size * 3) {
        throw std::invalid_argument("crop: need a CV_8UC3 image and size * size * 3 floats");
    }
    // As MediaPipe: rotation * 180.f in float, / M_PI in double.
    const auto degrees = static_cast<float>(rect.rotation * 180.0f / std::numbers::pi);
    cv::Point2f src[4];
    cv::RotatedRect({rect.cx, rect.cy}, {rect.w, rect.h}, degrees).points(src);
    const auto s = static_cast<float>(size);
    const cv::Point2f dst[4] = {{0, s}, {0, 0}, {s, 0}, {s, s}};

    thread_local cv::Mat warped;  // reused: no allocation per call
    cv::warpPerspective(bgr, warped, cv::getPerspectiveTransform(src, dst), {size, size},
                        cv::INTER_LINEAR, border);
    // BGR -> RGB and [0, 255] -> [0, 1] in one pass; warped is continuous.
    const uchar* p = warped.ptr<uchar>();
    for (std::size_t i = 0; i < out.size(); i += 3) {
        out[i] = p[i + 2] / 255.0f;
        out[i + 1] = p[i + 1] / 255.0f;
        out[i + 2] = p[i] / 255.0f;
    }
}

cv::Point2f to_image(float u, float v, const RotatedRect& rect) {
    const float c = std::cos(rect.rotation), s = std::sin(rect.rotation);
    const float dx = (u - 0.5f) * rect.w, dy = (v - 0.5f) * rect.h;
    return {rect.cx + c * dx - s * dy, rect.cy + s * dx + c * dy};
}

}  // namespace signstream
