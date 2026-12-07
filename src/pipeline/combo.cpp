#include "signstream/pipeline/combo.h"

namespace signstream {

std::optional<std::string_view> ComboDecoder::add(std::size_t label) {
    const std::uint32_t bit = 1u << label;
    for (const Combo& combo : kCombos) {
        if (!(combo.parts & bit)) {
            continue;
        }
        if (kept_ & ~combo.parts) {
            kept_ = 0;  // parts of another combo
        }
        kept_ |= bit;
        if (kept_ != combo.parts) {
            return std::nullopt;
        }
        kept_ = 0;
        return combo.name;
    }
    kept_ = 0;
    return kLabels[label];
}

}  // namespace signstream
