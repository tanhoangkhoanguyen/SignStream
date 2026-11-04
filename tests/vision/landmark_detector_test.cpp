#include "signstream/vision/landmark_detector.h"

#include <gtest/gtest.h>

#include <filesystem>
#include <optional>
#include <stdexcept>
#include <vector>

#include "golden.h"

namespace signstream {
namespace {

namespace fs = std::filesystem;

class LandmarkDetectorTest : public ::testing::Test {
protected:
    void SetUp() override {
        if (!fs::is_regular_file(kModels / "hand_landmarks_detector.onnx")) {
            GTEST_SKIP() << "run signstream.hands.get_models and convert_models (README)";
        }
        detector_.emplace(kModels / "hand_landmarks_detector.onnx", 0, 2);
    }
    std::optional<LandmarkDetector> detector_;  // after the skip check
};

// python/tests/golden: hands_onnx.hand_landmarks on Python's ROI of each palm
// after NMS (rois_out, nms_count), on 20 frames with both handednesses, each
// frame's ROIs in one batch (2 on 12 frames). #19 asks for 1 px; measured 6e-5
// px: both crops turn the rotation into degrees as MediaPipe does.
TEST_F(LandmarkDetectorTest, MatchesPythonGoldenOnTheSameRois) {
    const NpyArray rois = golden("rois_out.npy"), hands = golden("hands_out.npy");
    const NpyArray counts = golden("nms_count.npy");
    const std::vector<cv::Mat> frames = golden_frames();
    if (frames.empty()) {
        GTEST_SKIP() << "run signstream.hands.get_models (README)";
    }
    ASSERT_EQ(frames.size(), counts.data.size());
    constexpr std::size_t kHandRow = kLandmarks * 3 + 2;  // points, presence, P(right)
    DetectedHand hand{};
    std::vector<RotatedRect> frame_rois;
    std::size_t row = 0;
    for (std::size_t f = 0; f < frames.size(); ++f) {
        frame_rois.clear();
        for (std::size_t i = 0; i < counts.data[f]; ++i) {
            const float* r = &rois.data.at((row + i) * 5);
            frame_rois.push_back({r[0], r[1], r[2], r[3], r[4]});
        }
        detector_->run(frames[f], frame_rois);
        for (std::size_t i = 0; i < frame_rois.size(); ++i, ++row) {
            const float* e = &hands.data.at(row * kHandRow);
            const float presence = detector_->hand(i, frame_rois[i], hand);
            for (std::size_t j = 0; j < hand.points.size(); ++j) {
                ASSERT_NEAR(hand.points[j], e[j], 1e-3) << "frame " << f << " value " << j;
            }
            EXPECT_NEAR(presence, e[kLandmarks * 3], 1e-4) << "frame " << f;
            EXPECT_EQ(hand.right, e[kLandmarks * 3 + 1] > 0.5f) << "frame " << f;
        }
    }
    EXPECT_EQ(row, hands.shape.at(0));

    // Both handednesses in one batch: a hand of the left-hands photo (frame 0,
    // row 0) and one of the right-hands photo (frame 10, row 16) beside it.
    ASSERT_EQ(frames[0].rows, frames[10].rows);
    cv::Mat both;
    cv::hconcat(frames[0], frames[10], both);
    const std::size_t rows[] = {0, 16};
    std::vector<RotatedRect> mixed;
    for (const std::size_t r : rows) {
        const float* x = &rois.data.at(r * 5);
        mixed.push_back({x[0] + (r ? frames[0].cols : 0), x[1], x[2], x[3], x[4]});
    }
    detector_->run(both, mixed);
    for (std::size_t k = 0; k < 2; ++k) {
        detector_->hand(k, mixed[k], hand);
        EXPECT_EQ(hand.right, k == 1) << "hand " << k;
        EXPECT_EQ(hand.right, hands.data.at(rows[k] * kHandRow + kLandmarks * 3 + 1) > 0.5f);
    }
    EXPECT_THROW(detector_->run(frames[0], std::vector<RotatedRect>(3)), std::out_of_range);
}

TEST(LandmarkDetector, RejectsAnotherModel) {
    const fs::path palm = kModels / "hand_detector.onnx";
    if (!fs::is_regular_file(palm)) {
        GTEST_SKIP() << "run signstream.hands.convert_models (README)";
    }
    EXPECT_THROW(LandmarkDetector{palm}, std::runtime_error);
}

}  // namespace
}  // namespace signstream
