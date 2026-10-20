#pragma once

#include <string>

#include <opencv2/core/mat.hpp>
#include <opencv2/videoio.hpp>

namespace signstream {

// Frames of a video file, decoded with FFmpeg as OpenCV Python does. Returns
// every `stride`-th frame starting with the first, so ceil(N / stride) frames.
class Decoder {
public:
    // Throws std::invalid_argument if stride < 1, std::runtime_error if the
    // file cannot be opened.
    explicit Decoder(const std::string& path, int stride = 1);

    // Next BGR frame into `frame`, reusing its buffer. False at the end.
    bool next(cv::Mat& frame);

    double fps() const { return fps_; }  // of the source, not divided by stride
    // Container metadata; can differ from the frames decoded (hello_cv).
    long long frame_count() const { return frame_count_; }

private:
    cv::VideoCapture cap_;
    int stride_;
    int skip_ = 0;  // frames to drop before the next one
    double fps_;
    long long frame_count_;
};

}  // namespace signstream
