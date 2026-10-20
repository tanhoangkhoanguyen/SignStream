#include "core/decoder.h"

#include <stdexcept>

namespace signstream {

Decoder::Decoder(const std::string& path, int stride) : stride_(stride) {
    if (stride < 1) {
        throw std::invalid_argument("stride must be >= 1");
    }
    if (!cap_.open(path, cv::CAP_FFMPEG)) {
        throw std::runtime_error("cannot open video: " + path);
    }
    fps_ = cap_.get(cv::CAP_PROP_FPS);
    frame_count_ = static_cast<long long>(cap_.get(cv::CAP_PROP_FRAME_COUNT));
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
