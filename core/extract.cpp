#include "core/extract.h"

#include <span>

#include <opencv2/core/mat.hpp>

#include "core/prefetch_decoder.h"
#include "core/slots.h"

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

}  // namespace signstream
