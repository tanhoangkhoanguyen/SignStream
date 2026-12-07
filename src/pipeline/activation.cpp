#include "signstream/pipeline/activation.h"

#include <algorithm>
#include <iterator>

namespace signstream {

std::optional<std::size_t> Activation::step(const Probs& probs) {
    frames_[seen_++ % frames_.size()] = probs;
    idle_ = std::ranges::max_element(probs) - probs.begin() == kIdle ? idle_ + 1 : 0;
    if (idle_ >= rearm_) {
        last_.reset();
    }
    float top = 0, second = 0;  // the window's two largest sign sums, idle left out
    std::size_t label = 0;
    const std::size_t n = std::min(seen_, frames_.size());
    for (std::size_t c = 0; c < kIdle; ++c) {
        float s = 0;
        for (std::size_t i = 0; i < n; ++i) {
            s += frames_[i][c];
        }
        if (s > top) {
            second = top;
            top = s;
            label = c;
        } else if (s > second) {
            second = s;
        }
    }
    if (top - second <= tau_ * static_cast<float>(n) || last_ == label) {
        return std::nullopt;
    }
    last_ = label;
    return label;
}

}  // namespace signstream
