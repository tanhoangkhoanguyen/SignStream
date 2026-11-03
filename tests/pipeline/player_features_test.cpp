#include "signstream/pipeline/player_features.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include "golden.h"

namespace signstream {
namespace {

namespace fs = std::filesystem;

std::vector<int> ids(std::span<const PlayerFrame> players) {
    std::vector<int> out;
    for (const PlayerFrame& p : players) {
        out.push_back(p.id);
    }
    return out;
}

// Three men showing both hands (MediaPipe's photo side by side, the middle one
// mirrored) at 30 fps: players after standing still 0.5 s, each with both hands
// in slots; kept, idle, the frame their hands are lost; then gone.
TEST(PlayerFeatures, PlayersAfterHalfASecondKeptWhileTheirHandsAre) {
    const cv::Mat photo = cv::imread((kModels / "male_full_height_hands.jpg").string());
    if (photo.empty() || !fs::is_regular_file(kModels / "pose_detector.onnx")) {
        GTEST_SKIP() << "run signstream.hands.get_models and convert_models (README)";
    }
    cv::Mat mirrored, frame;
    cv::flip(photo, mirrored, 1);
    cv::hconcat(std::vector<cv::Mat>{photo, mirrored, photo}, frame);
    PlayerFeatures features(kModels);
    for (int k = 0; k < 15; ++k) {
        ASSERT_TRUE(features.run(frame, k / 30.0).empty()) << "frame " << k;
    }
    for (int k = 15; k < 17; ++k) {
        const auto players = features.run(frame, k / 30.0);
        ASSERT_EQ(ids(players), (std::vector{0, 1, 2})) << "frame " << k;
        for (const PlayerFrame& p : players) {
            EXPECT_EQ(p.hands, 2u);
            EXPECT_GT(p.raw[3], 0);  // both slots' wrists present
            EXPECT_GT(p.raw[kHandFloats + 3], 0);
            EXPECT_TRUE(std::ranges::any_of(p.features, [](float v) { return v != 0; }));
        }
    }
    const cv::Mat black = cv::Mat::zeros(frame.size(), frame.type());
    const auto lost = features.run(black, 17 / 30.0);
    ASSERT_EQ(ids(lost), (std::vector{0, 1, 2}));  // tracked hands kept them
    for (const PlayerFrame& p : lost) {
        EXPECT_EQ(p.hands, 0u);
        EXPECT_TRUE(std::ranges::all_of(p.features, [](float v) { return v == 0; }));  // idle
    }
    EXPECT_TRUE(features.run(black, 18 / 30.0).empty());
}

}  // namespace
}  // namespace signstream
