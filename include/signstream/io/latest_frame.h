#pragma once

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <mutex>
#include <thread>
#include <utility>

#include <opencv2/core/mat.hpp>

#include "signstream/io/decoder.h"

namespace signstream {

// A Decoder (usually a camera) read on its own thread into a one-frame slot: a
// newer frame replaces an unread one, so the reader always gets the newest and
// latency stays bounded however slow it is (#32). A file plays at its frame
// rate, so a recorded take stands in for the camera (#33).
class LatestFrame {
public:
    using Clock = std::chrono::steady_clock;

    // Opens the source here, with Decoder's arguments; throws as Decoder.
    template <class... Args>
    explicit LatestFrame(Args&&... args)
        : decoder_(std::forward<Args>(args)...), thread_([this] { capture(); }) {}
    ~LatestFrame();  // stops the thread

    // Newest unread frame into `frame`, waiting for one, and when it was
    // decoded. Swaps buffers as PrefetchDecoder::next. False once the source
    // ended and its last frame was read.
    bool next(cv::Mat& frame, Clock::time_point& captured);

    // Frames replaced before they were read.
    std::size_t dropped() const;

    double fps() const { return decoder_.fps(); }

private:
    void capture();  // the thread's loop

    Decoder decoder_;
    cv::Mat slot_;
    Clock::time_point captured_;
    bool fresh_ = false, done_ = false, stop_ = false;  // fresh_: slot_ unread
    std::size_t dropped_ = 0;
    mutable std::mutex mutex_;
    std::condition_variable changed_;
    std::jthread thread_;  // last: starts once the members above exist
};

}  // namespace signstream
