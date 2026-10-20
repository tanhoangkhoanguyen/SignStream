#include "core/landmark_detector.h"

#include <gtest/gtest.h>

#include <filesystem>
#include <optional>
#include <stdexcept>
#include <vector>

#include "core/tests/golden.h"

namespace signstream {
namespace {

namespace fs = std::filesystem;

class LandmarkDetectorTest : public ::testing::Test {
protected:
    void SetUp() override {
        if (!fs::is_regular_file(kModels / "hand_landmarks_detector.onnx")) {
            GTEST_SKIP() << "run python/get_models.py and python/convert_models.py";
        }
        detector_.emplace(kModels / "hand_landmarks_detector.onnx");
    }
    std::optional<LandmarkDetector> detector_;  // after the skip check
};

// python/tests/golden: hands_onnx.hand_landmarks on Python's ROI of each palm
// after NMS (rois_out, nms_count), on 20 frames with both handednesses. #19 asks
// for 1 px; measured 0.013 px (x, y), 0.034 px (z): Python's crop turns the
// float32 rotation into degrees in float32, C++ in double, so a few crop pixels
// differ by up to 3 levels.
TEST_F(LandmarkDetectorTest, MatchesPythonGoldenOnTheSameRois) {
    const NpyArray rois = golden("rois_out.npy"), hands = golden("hands_out.npy");
    const NpyArray counts = golden("nms_count.npy");
    const std::vector<cv::Mat> frames = golden_frames();
    if (frames.empty()) {
        GTEST_SKIP() << "run python/get_models.py";
    }
    ASSERT_EQ(frames.size(), counts.data.size());
    constexpr std::size_t kHandRow = kLandmarks * 3 + 2;  // points, presence, P(right)
    DetectedHand hand{};
    std::size_t row = 0;
    for (std::size_t f = 0; f < frames.size(); ++f) {
        for (int i = 0; i < counts.data[f]; ++i, ++row) {
            const float* r = &rois.data.at(row * 5);
            const float* e = &hands.data.at(row * kHandRow);
            const float presence = detector_->run(frames[f], {r[0], r[1], r[2], r[3], r[4]}, hand);
            for (std::size_t j = 0; j < hand.points.size(); ++j) {
                ASSERT_NEAR(hand.points[j], e[j], 0.1) << "frame " << f << " value " << j;
            }
            EXPECT_NEAR(presence, e[kLandmarks * 3], 1e-4) << "frame " << f;
            EXPECT_EQ(hand.right, e[kLandmarks * 3 + 1] > 0.5f) << "frame " << f;
        }
    }
    EXPECT_EQ(row, hands.shape.at(0));
}

TEST(LandmarkDetector, RejectsAnotherModel) {
    const fs::path palm = kModels / "hand_detector.onnx";
    if (!fs::is_regular_file(palm)) {
        GTEST_SKIP() << "run python/convert_models.py";
    }
    EXPECT_THROW(LandmarkDetector{palm}, std::runtime_error);
}

}  // namespace
}  // namespace signstream
