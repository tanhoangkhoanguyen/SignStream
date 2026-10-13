#include "core/normalize.h"

#include <algorithm>

namespace signstream {

HandBox hand_box(std::span<const float, kHandFloats> hand) {
    float lo_x = hand[0], hi_x = hand[0], lo_y = hand[1], hi_y = hand[1];
    for (std::size_t i = kChannels; i < kHandFloats; i += kChannels) {
        lo_x = std::min(lo_x, hand[i]);
        hi_x = std::max(hi_x, hand[i]);
        lo_y = std::min(lo_y, hand[i + 1]);
        hi_y = std::max(hi_y, hand[i + 1]);
    }
    const float side = kBoxMargin * std::max(hi_x - lo_x, hi_y - lo_y);
    if (hand[3] <= 0 || side < 1) {
        return {};
    }
    // Centered on the hand, same operation order as python/features.py.
    return {(lo_x + hi_x) / 2 - side / 2, (lo_y + hi_y) / 2 - side / 2, side, true};
}

void normalize_hand(std::span<const float, kHandFloats> hand, const HandBox& box,
                    std::span<float, kHandFloats> out) {
    if (!box.valid) {
        std::ranges::fill(out, 0.0f);
        return;
    }
    for (std::size_t i = 0; i < kHandFloats; i += kChannels) {
        out[i] = (hand[i] - box.x0) / box.side;
        out[i + 1] = (hand[i + 1] - box.y0) / box.side;
        out[i + 2] = hand[i + 2] / box.side;
        out[i + 3] = 1;
    }
}

}  // namespace signstream
