#include "signstream/vision/hand_tracker.h"

#include <gtest/gtest.h>

#include <cmath>
#include <filesystem>
#include <vector>

#include "golden.h"

namespace signstream {
namespace {

namespace fs = std::filesystem;

// python/tests/golden: HandPipeline.track on take() of each test photo: hands
// moving (tracked), 2 black frames (lost), back (found), one hidden (lost),
// back while the other is tracked (found). One tracker, reset between takes.
// Same hands and detector frames; landmarks within 0.5 px mean per hand
// (test_hands_parity.py's bound), measured <= 0.15. Tracking feeds landmarks
// back into the next crop, so the ~1e-4 px palm ROI difference (NMS) grows
// over tracked frames; Python against itself with an ROI moved 1e-4 px grows
// the same way.
TEST(HandTracker, MatchesPythonGolden) {
    const std::vector<cv::Mat> photos = golden_photos();
    if (photos.empty() || !fs::is_regular_file(kModels / "hand_detector.onnx")) {
        GTEST_SKIP() << "run signstream.hands.get_models and convert_models (README)";
    }
    const NpyArray hands = golden("track_out.npy"), frames = golden("track_frames.npy");
    constexpr std::size_t kRow = kLandmarks * 3 + 1;  // points, right
    HandTracker tracker(kModels);
    std::vector<DetectedHand> out;
    std::size_t f = 0, row = 0;
    for (const cv::Mat& photo : photos) {
        tracker.reset();
        for (const cv::Mat& frame : golden_take(photo)) {
            const std::size_t runs = tracker.detector_runs();
            tracker.track(frame, out);
            EXPECT_EQ(tracker.detector_runs() - runs, frames.data.at(2 * f + 1)) << "frame " << f;
            ASSERT_EQ(out.size(), frames.data.at(2 * f)) << "frame " << f;
            for (const DetectedHand& hand : out) {
                const float* e = &hands.data.at(row++ * kRow);
                double error = 0;
                for (std::size_t j = 0; j < hand.points.size(); ++j) {
                    error += std::abs(hand.points[j] - e[j]);
                }
                EXPECT_LT(error / hand.points.size(), 0.5) << "frame " << f;
                EXPECT_EQ(hand.right, e[kRow - 1] == 1) << "frame " << f;
            }
            ++f;
        }
    }
    EXPECT_EQ(f, frames.shape.at(0));
    EXPECT_EQ(row, hands.shape.at(0));
    EXPECT_EQ(tracker.detector_runs(), 8u);  // 4 of 15 frames per take
}

}  // namespace
}  // namespace signstream
