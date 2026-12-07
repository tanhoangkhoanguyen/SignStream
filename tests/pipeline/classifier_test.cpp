#include "signstream/pipeline/classifier.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include "golden.h"

namespace signstream {
namespace {

namespace fs = std::filesystem;

const fs::path kModel = kModels / "classifier.onnx";

#define SKIP_WITHOUT_CLASSIFIER()                                          if (!fs::is_regular_file(kModel)) {                                        GTEST_SKIP() << "run signstream.train.export (README)";           }

PlayerFrame player(std::size_t hands, const float* features) {
    PlayerFrame p{};
    p.hands = hands;
    std::copy(features, features + kFeatures, p.features.begin());
    return p;
}

// Players with hands: the softmax of their own model run, in player order;
// a player without hands: idle, whatever the features.
TEST(Classifier, SoftmaxPerPlayerAndIdleWithoutHands) {
    SKIP_WITHOUT_CLASSIFIER();
    const NpyArray rows = golden("normalize_out.npy");  // features of synthetic frames
    ASSERT_GE(rows.data.size(), 3 * kFeatures);
    const std::vector<PlayerFrame> players{player(2, &rows.data[0]), player(0, &rows.data[kFeatures]),
                                           player(1, &rows.data[2 * kFeatures])};
    Classifier classifier(kModel);
    const auto probs = classifier.run(players);
    ASSERT_EQ(probs.size(), 3u);

    OnnxModel single(kModel);
    for (const std::size_t i : {0, 2}) {
        std::ranges::copy(players[i].features, single.input().begin());
        single.run();
        const auto logits = single.output(0);
        double sum = 0;
        for (const float l : logits) {
            sum += std::exp(l);
        }
        for (std::size_t c = 0; c < kLabels.size(); ++c) {
            EXPECT_NEAR(probs[i][c], std::exp(logits[c]) / sum, 1e-6) << "player " << i << ", class " << c;
        }
    }
    Probs idle{};
    idle[kIdle] = 1;
    EXPECT_EQ(probs[1], idle);
    EXPECT_NE(probs[0], probs[2]);
}

TEST(Classifier, NoPlayers) {
    SKIP_WITHOUT_CLASSIFIER();
    Classifier classifier(kModel);
    EXPECT_TRUE(classifier.run({}).empty());
}

// The model's bytes with `from` replaced by `to` (same length, so the file stays valid).
void expect_load_fails(const std::string& from, const std::string& to) {
    std::ifstream in(kModel, std::ios::binary);
    std::string bytes((std::istreambuf_iterator<char>(in)), {});
    const std::size_t at = bytes.find(from);
    ASSERT_NE(at, std::string::npos) << from;
    bytes.replace(at, to.size(), to);
    const fs::path patched = fs::temp_directory_path() / "signstream_classifier_patched.onnx";
    std::ofstream(patched, std::ios::binary) << bytes;
    EXPECT_THROW(Classifier{patched}, std::runtime_error) << to;
    fs::remove(patched);
}

TEST(Classifier, OtherLabelsFailAtLoad) {
    SKIP_WITHOUT_CLASSIFIER();
    expect_load_fails("unlimited_void", "unlimited_voix");
}

// τ comes from the model: its "tau" metadata (key, then a 3-byte value "0.x").
TEST(Classifier, TauFromTheModel) {
    SKIP_WITHOUT_CLASSIFIER();
    const float tau = Classifier(kModel).tau();
    EXPECT_GT(tau, 0.0f);
    EXPECT_LT(tau, 1.0f);
    EXPECT_FLOAT_EQ(tau, std::stof(OnnxModel(kModel).metadata("tau")));
    const std::string key("\x03tau\x12\x03", 6);
    expect_load_fails(key, "\x03tav");      // no tau
    expect_load_fails(key, key + "1");      // tau 1.x: out of (0, 1)
    expect_load_fails(key, key + "x");      // not a number
    expect_load_fails(key, key + ".9x");    // a number, then junk
}

}  // namespace
}  // namespace signstream
