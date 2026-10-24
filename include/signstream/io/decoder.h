#pragma once

#include <string>

#include <opencv2/core/mat.hpp>
#include <opencv2/videoio.hpp>

namespace signstream {

// Camera mode, as python/signstream/data/record.py records: 640x480 @ 30 fps.
inline constexpr int kCameraWidth = 640;
inline constexpr int kCameraHeight = 480;
inline constexpr int kCameraFps = 30;

// Frames of a video file or a webcam. Returns every `stride`-th frame starting
// with the first, so ceil(N / stride) frames of a file.
class Decoder {
public:
    // Both throw std::invalid_argument if stride < 1, std::runtime_error if
    // the source cannot be opened.
    // File, decoded with FFmpeg as OpenCV Python does.
    explicit Decoder(const std::string& path, int stride = 1);
    // Camera `index`, asked for the camera mode above (it may give another).
    explicit Decoder(int index, int stride = 1);

    // Next BGR frame into `frame`, reusing its buffer. False at the end.
    bool next(cv::Mat& frame);

    double fps() const { return fps_; }  // of the source, not divided by stride
    // Container metadata; can differ from the frames decoded (hello_cv).
    // -1 for a camera.
    long long frame_count() const { return frame_count_; }

private:
    cv::VideoCapture cap_;
    int stride_;
    int skip_ = 0;  // frames to drop before the next one
    double fps_;
    long long frame_count_;
};

}  // namespace signstream
