#include "signstream/io/decoder.h"

#include <stdexcept>
#include <string>

namespace signstream {
namespace {

#ifdef _WIN32
constexpr int kCameraApi = cv::CAP_MSMF;  // as record.py
#else
constexpr int kCameraApi = cv::CAP_ANY;
#endif

}  // namespace

Decoder::Decoder(const std::string& path) {
    if (!cap_.open(path, cv::CAP_FFMPEG)) {
        throw std::runtime_error("cannot open video: " + path);
    }
    fps_ = cap_.get(cv::CAP_PROP_FPS);
    frame_count_ = static_cast<long long>(cap_.get(cv::CAP_PROP_FRAME_COUNT));
}

Decoder::Decoder(int index) {
    if (!cap_.open(index, kCameraApi)) {
        throw std::runtime_error("cannot open camera " + std::to_string(index));
    }
    cap_.set(cv::CAP_PROP_FRAME_WIDTH, kCameraWidth);
    cap_.set(cv::CAP_PROP_FRAME_HEIGHT, kCameraHeight);
    cap_.set(cv::CAP_PROP_FPS, kCameraFps);
    fps_ = cap_.get(cv::CAP_PROP_FPS);
    frame_count_ = -1;
}

bool Decoder::next(cv::Mat& frame) { return cap_.read(frame); }

}  // namespace signstream
