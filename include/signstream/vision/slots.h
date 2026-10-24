#pragma once

#include <array>
#include <span>

#include "signstream/frame.h"

namespace signstream {

struct DetectedHand {
    std::array<float, kLandmarks * 3> points;  // x, y, z per landmark, pixels (z scaled like x)
    bool right;                                // handedness label is "Right"
};

// Detected hands (at most 2) -> raw (2, 21, 4) frame (docs/FORMAT.md, Hand slots).
// Two hands: smaller wrist x -> slot 0 (ties keep detection order). One hand:
// right -> slot 0, left -> slot 1. Missing slots are all zeros.
// Throws std::invalid_argument on more than 2 hands.
void assign_slots(std::span<const DetectedHand> hands, std::span<float, kFrameFloats> frame);

}  // namespace signstream
