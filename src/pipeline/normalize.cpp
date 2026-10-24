#include "signstream/pipeline/normalize.h"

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
    // Centered on the hand, same operation order as python/signstream/etl/features.py.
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

void normalize(std::span<const float, kFrameFloats> frame, std::span<float, kFeatures> out) {
    const auto h0 = frame.first<kHandFloats>(), h1 = frame.last<kHandFloats>();
    const HandBox b0 = hand_box(h0), b1 = hand_box(h1);
    normalize_hand(h0, b0, out.first<kHandFloats>());
    normalize_hand(h1, b1, out.subspan<kHandFloats, kHandFloats>());

    const bool both = b0.valid && b1.valid;
    const float mean_side = (b0.side + b1.side) / 2;
    out[kFrameFloats] = both ? (h1[0] - h0[0]) / mean_side : 0;  // wrist = landmark 0
    out[kFrameFloats + 1] = both ? (h1[1] - h0[1]) / mean_side : 0;
}

}  // namespace signstream
