#include "signstream/io/latest_frame.h"

namespace signstream {

LatestFrame::~LatestFrame() {
    std::lock_guard lock(mutex_);
    stop_ = true;
}  // thread_ joins here, after its current frame

void LatestFrame::capture() {
    cv::Mat frame;  // decoded unlocked, then swapped into the slot
    for (;;) {
        const bool decoded = decoder_.next(frame);
        const Clock::time_point now = Clock::now();
        std::lock_guard lock(mutex_);
        if (stop_) {
            return;
        }
        if (!decoded) {
            done_ = true;
            changed_.notify_all();
            return;
        }
        if (fresh_) {
            ++dropped_;
        }
        std::swap(frame, slot_);
        captured_ = now;
        fresh_ = true;
        changed_.notify_all();
    }
}

bool LatestFrame::next(cv::Mat& frame, Clock::time_point& captured) {
    std::unique_lock lock(mutex_);
    changed_.wait(lock, [this] { return fresh_ || done_; });
    if (!fresh_) {
        return false;
    }
    std::swap(frame, slot_);
    captured = captured_;
    fresh_ = false;
    return true;
}

std::size_t LatestFrame::dropped() const {
    std::lock_guard lock(mutex_);
    return dropped_;
}

}  // namespace signstream
