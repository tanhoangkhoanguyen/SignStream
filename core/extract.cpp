#include "core/extract.h"

#include <span>

#include <opencv2/core/mat.hpp>

#include "core/decoder.h"
#include "core/slots.h"

namespace signstream {

void extract_take(const std::string& path, int stride, HandTracker& tracker,
                  std::vector<float>& out) {
    Decoder decoder(path, stride);
    tracker.reset();
    out.clear();
    cv::Mat frame;
    std::vector<DetectedHand> hands;
    while (decoder.next(frame)) {
        tracker.track(frame, hands);
        out.resize(out.size() + kFrameFloats);
        assign_slots(hands, std::span<float, kFrameFloats>(out.end() - kFrameFloats, kFrameFloats));
    }
}

}  // namespace signstream
