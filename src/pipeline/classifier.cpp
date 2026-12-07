#include "signstream/pipeline/classifier.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <stdexcept>
#include <string>

#include "signstream/vision/person_tracker.h"

namespace signstream {

Classifier::Classifier(const std::filesystem::path& model) : model_(model, 1, kMaxPlayers) {
    std::string labels;
    for (const std::string_view label : kLabels) {
        labels.append(labels.empty() ? "" : ",").append(label);
    }
    const std::string stored = model_.metadata("labels");
    if (stored != labels) {
        throw std::runtime_error("classifier labels \"" + stored + "\", expected \"" + labels + "\"");
    }
    const std::string tau = model_.metadata("tau");
    // A parse error leaves tau_ at 0 and stops before the end.
    const char* last = tau.data() + tau.size();
    if (std::from_chars(tau.data(), last, tau_).ptr != last || !(tau_ > 0 && tau_ < 1)) {
        throw std::runtime_error("classifier tau \"" + tau + "\", expected a number in (0, 1)");
    }
    if (model_.input().size() != kMaxPlayers * kFeatures || model_.output_count() != 1 ||
        model_.output(0).size() != kLabels.size()) {
        throw std::runtime_error("classifier must map (n, 170) features to (n, 13) logits");
    }
}

std::span<const Probs> Classifier::run(std::span<const PlayerFrame> players) {
    probs_.resize(players.size());
    std::size_t n = 0;
    for (const PlayerFrame& p : players) {
        if (p.hands > 0) {
            std::ranges::copy(p.features, model_.input().begin() + n++ * kFeatures);
        }
    }
    if (n > 0) {
        model_.run(n);
    }
    const float* logits = model_.output(0).data();
    for (std::size_t i = 0; i < players.size(); ++i) {
        Probs& out = probs_[i];
        if (players[i].hands == 0) {
            out.fill(0);
            out[kIdle] = 1;
            continue;
        }
        const float top = *std::max_element(logits, logits + out.size());
        float sum = 0;
        for (std::size_t c = 0; c < out.size(); ++c) {
            sum += out[c] = std::exp(logits[c] - top);
        }
        for (float& p : out) {
            p /= sum;
        }
        logits += out.size();
    }
    return probs_;
}

}  // namespace signstream
