#include "signstream/io/decoder.h"

#include <stdexcept>
#include <string>

namespace signstream {
namespace {

int checked_stride(int stride) {
    if (stride < 1) {
        throw std::invalid_argument("stride must be >= 1");
    }
    return stride;
}

#ifdef _WIN32
constexpr int kCameraApi = cv::CAP_MSMF;  // as record.py
#else
constexpr int kCameraApi = cv::CAP_ANY;
#endif

}  // namespace

Decoder::Decoder(const std::string& path, int stride) : stride_(checked_stride(stride)) {
    if (!cap_.open(path, cv::CAP_FFMPEG)) {
        throw std::runtime_error("cannot open video: " + path);
    }
    fps_ = cap_.get(cv::CAP_PROP_FPS);
    frame_count_ = static_cast<long long>(cap_.get(cv::CAP_PROP_FRAME_COUNT));
}

Decoder::Decoder(int index, int stride) : stride_(checked_stride(stride)) {
    if (!cap_.open(index, kCameraApi)) {
        throw std::runtime_error("cannot open camera " + std::to_string(index));
    }
    cap_.set(cv::CAP_PROP_FRAME_WIDTH, kCameraWidth);
    cap_.set(cv::CAP_PROP_FRAME_HEIGHT, kCameraHeight);
    cap_.set(cv::CAP_PROP_FPS, kCameraFps);
    fps_ = cap_.get(cv::CAP_PROP_FPS);
    frame_count_ = -1;
}

bool Decoder::next(cv::Mat& frame) {
    // Dropped frames are only grabbed: decoded but not converted to BGR.
    for (; skip_ > 0; --skip_) {
        if (!cap_.grab()) {
            return false;
        }
    }
    skip_ = stride_ - 1;
    return cap_.read(frame);
}

}  // namespace signstream
