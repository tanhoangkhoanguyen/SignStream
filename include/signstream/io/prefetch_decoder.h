#pragma once

#include <condition_variable>
#include <cstddef>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/core/mat.hpp>

#include "signstream/io/decoder.h"

namespace signstream {

// Frames decoded ahead, at most. Decoding is far faster than inference
// (bench/ort.md), so a few keep it fed. ~1 MB each at 640x480.
inline constexpr std::size_t kPrefetchFrames = 4;

// A file Decoder on its own thread, so decoding overlaps inference (#27). Same
// frames as Decoder; the thread waits while kPrefetchFrames are unread, so
// memory stays bounded.
class PrefetchDecoder {
public:
    // Opens the file here; throws as Decoder.
    PrefetchDecoder(const std::string& path, int stride);
    ~PrefetchDecoder();  // stops the thread

    // Next frame into `frame`, swapping buffers: the thread decodes into
    // frame's old buffer later, so keep no other reference to it. False at the end.
    bool next(cv::Mat& frame);

private:
    void decode();  // the thread's loop

    Decoder decoder_;
    std::vector<cv::Mat> slots_;        // ring of decoded frames
    std::size_t head_ = 0, count_ = 0;  // first unread slot, unread slots
    bool done_ = false, stop_ = false;
    std::mutex mutex_;
    std::condition_variable changed_;
    std::jthread thread_;  // last: starts once the members above exist
};

}  // namespace signstream
