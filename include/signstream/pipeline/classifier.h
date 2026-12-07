#pragma once

#include <array>
#include <filesystem>
#include <span>
#include <vector>

#include "signstream/labels.h"
#include "signstream/pipeline/player_features.h"
#include "signstream/vision/onnx_model.h"

namespace signstream {

// Class probabilities in kLabels order.
using Probs = std::array<float, kLabels.size()>;

// models/classifier.onnx (signstream.train.export) on each player's features.
class Classifier {
public:
    // Throws std::runtime_error if the model's "labels" metadata is not kLabels
    // or its shapes are not (n, kFeatures) -> (n, kLabels.size()); as OnnxModel.
    explicit Classifier(const std::filesystem::path& model);

    // Probabilities per player (softmax), valid until the next call. Players
    // with hands go through the model in one batch; players without hands are
    // idle without it, as in training. At most kMaxPlayers players.
    std::span<const Probs> run(std::span<const PlayerFrame> players);

private:
    OnnxModel model_;
    std::vector<Probs> probs_;
};

}  // namespace signstream
