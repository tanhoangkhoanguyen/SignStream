#pragma once

#include <cstddef>
#include <optional>
#include <vector>

#include "signstream/labels.h"

namespace signstream {

// Single-time activation for one player (after Köpüklü et al., FG 2019;
// docs/TRAINING.md §8). The probabilities of the last window frames are
// averaged; the top sign fires when it beats the second sign by more than tau,
// idle left out. A sign other than the last fired one fires at once; the same
// one again only after rearm idle frames in a row, so holding a sign fires it once.
class Activation {
public:
    explicit Activation(float tau, std::size_t window = 10, std::size_t rearm = 15)
        : tau_(tau), rearm_(rearm), frames_(window) {}

    // The next frame's probabilities: the label index (kLabels) that fires now, if any.
    std::optional<std::size_t> step(const Probs& probs);

private:
    float tau_;
    std::size_t rearm_;
    std::vector<Probs> frames_;  // the last window frames, a ring
    std::size_t seen_ = 0;       // frames so far
    std::size_t idle_ = 0;       // idle frames in a row
    std::optional<std::size_t> last_;  // last fired, until rearm idle frames
};

}  // namespace signstream
