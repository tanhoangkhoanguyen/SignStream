#include "signstream/pipeline/frame_features.h"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <filesystem>
#include <span>
#include <vector>

#include "golden.h"

namespace signstream {
namespace {

namespace fs = std::filesystem;

// python/tests/golden: track_slots, the Python tracker's frames on golden_take()
// of each photo. Live features must be those frames normalized, frame after
// frame: same hand count, all zeros with no hands, otherwise close (the
// tracker's landmarks differ by up to 0.5 px mean per hand, hand_tracker_test).
TEST(FrameFeatures, MatchesNormalizedPythonGolden) {
    const std::vector<cv::Mat> photos = golden_photos();
    if (photos.empty() || !fs::is_regular_file(kModels / "hand_detector.onnx")) {
        GTEST_SKIP() << "run signstream.hands.get_models and convert_models (README)";
    }
    const NpyArray slots = golden("track_slots.npy");
    std::array<float, kFeatures> got, expected;
    std::size_t f = 0;
    for (const cv::Mat& photo : photos) {
        FrameFeatures features(kModels);  // a new session per take, as the golden
        for (const cv::Mat& frame : golden_take(photo)) {
            const std::span<const float, kFrameFloats> raw(&slots.data.at(f * kFrameFloats), kFrameFloats);
            normalize(raw, expected);
            std::size_t hands = 0;
            for (std::size_t h = 0; h < 2; ++h) {
                hands += raw[h * kHandFloats + 3] > 0;  // wrist presence
            }
            ASSERT_EQ(features.run(frame, got), hands) << "frame " << f;
            double error = 0;
            for (std::size_t i = 0; i < kFeatures; ++i) {
                error += std::abs(got[i] - expected[i]);
                if (hands == 0) {
                    ASSERT_EQ(got[i], 0) << "frame " << f << " feature " << i;
                }
            }
            EXPECT_LT(error / kFeatures, 2e-3) << "frame " << f;  // measured <= 6e-4
            ++f;
        }
    }
    EXPECT_EQ(f, slots.shape.at(0));
}

}  // namespace
}  // namespace signstream
