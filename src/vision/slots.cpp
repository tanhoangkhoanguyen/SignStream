#include "signstream/vision/slots.h"

#include <algorithm>
#include <stdexcept>

namespace signstream {

void assign_slots(std::span<const DetectedHand> hands, std::span<float, kFrameFloats> frame) {
    if (hands.size() > 2) {
        throw std::invalid_argument("assign_slots: expected at most 2 hands");
    }
    std::array<std::size_t, 2> slots = {0, 1};
    if (hands.size() == 2 && hands[0].points[0] > hands[1].points[0]) {
        slots = {1, 0};
    } else if (hands.size() == 1) {
        slots[0] = hands[0].right ? 0 : 1;
    }

    std::ranges::fill(frame, 0.0f);
    for (std::size_t h = 0; h < hands.size(); ++h) {
        float* out = frame.data() + slots[h] * kHandFloats;
        for (std::size_t i = 0; i < kLandmarks; ++i) {
            std::copy_n(hands[h].points.data() + i * 3, 3, out + i * kChannels);
            out[i * kChannels + 3] = 1;
        }
    }
}

}  // namespace signstream
