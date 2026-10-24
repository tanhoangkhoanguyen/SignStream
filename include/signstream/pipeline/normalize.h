#pragma once

#include <span>

#include "signstream/frame.h"

namespace signstream {

inline constexpr float kBoxMargin = 1.2f;  // box side = 1.2 x the hand's longer side
inline constexpr std::size_t kFeatures = kFrameFloats + 2;  // both hands + wrist vector = 170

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

// Raw (2, 21, 4) frame -> model input: both normalized hands, then the wrist
// vector (wrist1 - wrist0) / mean box side, or (0, 0) unless both hands are valid.
void normalize(std::span<const float, kFrameFloats> frame, std::span<float, kFeatures> out);

}  // namespace signstream
