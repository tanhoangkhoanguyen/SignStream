#pragma once

#include <array>
#include <cstddef>
#include <string_view>

namespace signstream {

// Class labels in the classifier's output order, as python/signstream/data/labels.py.
// The model stores its own list (metadata "labels"), checked against this one.
inline constexpr std::array<std::string_view, 13> kLabels{
    "unlimited_void", "malevolent_shrine", "chimera_shadow_garden",
    "coffin_of_the_iron_mountain", "divine_dogs", "nue", "mahoraga", "uro", "ishigori", "yuta",
    "mahito_upper", "mahito_lower", "idle"};

inline constexpr std::size_t kIdle = kLabels.size() - 1;
static_assert(kLabels[kIdle] == "idle");

// Class probabilities in kLabels order.
using Probs = std::array<float, kLabels.size()>;

}  // namespace signstream
