#pragma once

#include <span>
#include <string>

#include <opencv2/core/mat.hpp>

#include "signstream/frame.h"

namespace signstream {

// The present hands of a raw (2, 21, 4) frame drawn onto a BGR image, in place:
// MediaPipe's skeleton, slot 0 red, slot 1 blue (python/signstream/viz.py).
void draw_hands(cv::Mat& image, std::span<const float, kFrameFloats> frame);

// One line of status text at the top left (line 0 first), readable on any background.
void draw_status(cv::Mat& image, const std::string& text, int line = 0);

}  // namespace signstream
