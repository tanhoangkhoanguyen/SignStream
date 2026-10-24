#include "signstream/io/prefetch_decoder.h"

#include <utility>

namespace signstream {

PrefetchDecoder::PrefetchDecoder(const std::string& path, int stride)
    : decoder_(path, stride), slots_(kPrefetchFrames), thread_([this] { decode(); }) {}

PrefetchDecoder::~PrefetchDecoder() {
    {
        std::lock_guard lock(mutex_);
        stop_ = true;
    }
    changed_.notify_all();
}  // thread_ joins here

void PrefetchDecoder::decode() {
    std::unique_lock lock(mutex_);
    while (!done_) {
        changed_.wait(lock, [this] { return count_ < slots_.size() || stop_; });
        if (stop_) {
            return;
        }
        // The reader never touches a free slot, so decode unlocked.
        cv::Mat& slot = slots_[(head_ + count_) % slots_.size()];
        lock.unlock();
        const bool decoded = decoder_.next(slot);
        lock.lock();
        if (decoded) {
            ++count_;
        } else {
            done_ = true;
        }
        changed_.notify_all();
    }
}

bool PrefetchDecoder::next(cv::Mat& frame) {
    std::unique_lock lock(mutex_);
    changed_.wait(lock, [this] { return count_ > 0 || done_; });
    if (count_ == 0) {
        return false;
    }
    std::swap(frame, slots_[head_]);
    head_ = (head_ + 1) % slots_.size();
    --count_;
    changed_.notify_all();
    return true;
}

}  // namespace signstream
