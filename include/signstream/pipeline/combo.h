#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>

#include "signstream/labels.h"

namespace signstream {

// Index of a label in kLabels; compile error if missing.
consteval std::size_t label_index(std::string_view label) {
    for (std::size_t i = 0; i < kLabels.size(); ++i) {
        if (kLabels[i] == label) {
            return i;
        }
    }
    throw "not a label";
}

struct Combo {
    std::string_view name;
    std::uint32_t parts;  // bit i: kLabels[i] is a part
};

// data/PROTOCOL.md, Combos.
inline constexpr std::array<Combo, 2> kCombos{{
    {"triple_domain", 1u << label_index("uro") | 1u << label_index("ishigori") | 1u << label_index("yuta")},
    {"self_embodiment", 1u << label_index("mahito_upper") | 1u << label_index("mahito_lower")},
}};

// Fired signs (Activation, any player) -> what to show. Combo parts are kept,
// with no time limit, until all parts of their combo fired, in any order, by
// one player or several: then the combo fires. Parts never show on their own;
// a sign outside the kept parts' combo drops them and counts on its own.
class ComboDecoder {
public:
    // Sign label fired: the sign's name, a combo's name, or nothing (a combo part).
    std::optional<std::string_view> add(std::size_t label);

private:
    std::uint32_t kept_ = 0;  // bit i: part kLabels[i] fired
};

}  // namespace signstream
