#pragma once

#include <span>

#include "core/frame.h"

namespace signstream {

inline constexpr float kBoxMargin = 1.2f;  // box side = 1.2 x the hand's longer side

// Square box around one hand (docs/FORMAT.md, Normalization). A hand that is
// missing or whose box is under 1 px is invalid.
struct HandBox {
    float x0 = 0, y0 = 0;  // corner, pixels
    float side = 1;
    bool valid = false;
};

HandBox hand_box(std::span<const float, kHandFloats> hand);

// x, y -> [0, 1] in the box, z / side, presence 1; all zeros if invalid.
void normalize_hand(std::span<const float, kHandFloats> hand, const HandBox& box,
                    std::span<float, kHandFloats> out);

}  // namespace signstream
