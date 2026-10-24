#include "signstream/pipeline/extract.h"

#include <algorithm>
#include <atomic>
#include <exception>
#include <mutex>
#include <span>
#include <thread>

#include <opencv2/core/mat.hpp>

#include "signstream/io/prefetch_decoder.h"
#include "signstream/vision/slots.h"

namespace signstream {

void extract_take(const std::string& path, int stride, HandTracker& tracker,
                  std::vector<float>& out, StageTimes* times) {
    auto start = times ? StageTimes::Clock::now() : StageTimes::Clock::time_point{};
    PrefetchDecoder decoder(path, stride);  // opening counts as decode
    tracker.reset();
    out.clear();
    cv::Mat frame;
    std::vector<DetectedHand> hands;
    while (decoder.next(frame)) {
        if (times) {
            times->add(StageTimes::kDecode, start);
        }
        tracker.track(frame, hands, times);
        out.resize(out.size() + kFrameFloats);
        assign_slots(hands, std::span<float, kFrameFloats>(out.end() - kFrameFloats, kFrameFloats));
        if (times) {
            start = StageTimes::Clock::now();
        }
    }
}

int worker_count() {
    return std::max(1, static_cast<int>(std::thread::hardware_concurrency()) / kWorkerThreads);
}

void extract_takes(std::span<const Take> takes, int stride, const std::filesystem::path& models_dir,
                   const std::function<void(const Take&, const std::vector<float>&)>& done,
                   StageTimes* times) {
    std::atomic<std::size_t> next = 0;  // the next take to claim
    std::mutex mutex;                   // guards done, times and error
    std::exception_ptr error;
    const auto work = [&] {
        try {
            HandTracker tracker(models_dir, kWorkerThreads);
            std::vector<float> frames;
            StageTimes local;
            for (std::size_t i; (i = next++) < takes.size();) {
                extract_take(takes[i].path, stride, tracker, frames, times ? &local : nullptr);
                std::lock_guard lock(mutex);
                done(takes[i], frames);
            }
            std::lock_guard lock(mutex);
            if (times) {
                times->merge(local);
            }
        } catch (...) {
            std::lock_guard lock(mutex);
            if (!error) {
                error = std::current_exception();
            }
            next = takes.size();
        }
    };
    {
        std::vector<std::jthread> workers;
        for (std::size_t w = 0; w < std::min<std::size_t>(worker_count(), takes.size()); ++w) {
            workers.emplace_back(work);
        }
    }  // joined
    if (error) {
        std::rethrow_exception(error);
    }
}

}  // namespace signstream
