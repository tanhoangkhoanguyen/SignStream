#pragma once

#include <span>

#include <opencv2/core/mat.hpp>

namespace signstream {

// Image region in pixels; rotation in radians, positive = clockwise on screen.
struct RotatedRect {
    float cx, cy, w, h;
    float rotation = 0;
};

// The whole image padded to a centered square (the palm detector's input).
RotatedRect letterbox(int width, int height);

// BGR uint8 image -> `rect` warped to size x size, RGB float32 in [0, 1], HWC
// (the models' NHWC input, batch 1). As MediaPipe's OpenCV ImageToTensor: rect
// corners -> output corners, perspective warp, bilinear. border is
// cv::BORDER_CONSTANT (0, palm detector) or cv::BORDER_REPLICATE (landmark model).
// Throws std::invalid_argument unless bgr is CV_8UC3 and out holds size * size * 3.
void crop(const cv::Mat& bgr, const RotatedRect& rect, int size, int border, std::span<float> out);

// (u, v) in [0, 1] of a crop of rect -> image pixels: the inverse of crop(), as
// MediaPipe's projection matrix.
cv::Point2f to_image(float u, float v, const RotatedRect& rect);

}  // namespace signstream
