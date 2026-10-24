#pragma once

#include <cstddef>

namespace signstream {

// Raw landmark frame layout (docs/FORMAT.md): (2 hands, 21 landmarks, 4 channels:
// x, y, z, presence), float32, C order.
inline constexpr std::size_t kLandmarks = 21;
inline constexpr std::size_t kChannels = 4;
inline constexpr std::size_t kHandFloats = kLandmarks * kChannels;
inline constexpr std::size_t kFrameFloats = 2 * kHandFloats;

}  // namespace signstream
