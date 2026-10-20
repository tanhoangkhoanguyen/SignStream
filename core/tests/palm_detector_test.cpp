#include "core/palm_detector.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

namespace signstream {
namespace {

namespace fs = std::filesystem;

const fs::path kModels = fs::path(SIGNSTREAM_SOURCE_DIR) / "models";

class PalmDetectorTest : public ::testing::Test {
protected:
    void SetUp() override {
        if (!fs::is_regular_file(kModels / "hand_detector.onnx")) {
            GTEST_SKIP() << "run python/get_models.py and python/convert_models.py";
        }
        detector_.emplace(kModels / "hand_detector.onnx");
    }
    float max_logit(const cv::Mat& bgr) {
        detector_->run(bgr);
        return *std::ranges::max_element(detector_->raw_scores());
    }
    std::optional<PalmDetector> detector_;  // after the skip check
};

TEST_F(PalmDetectorTest, InputIsTheLetterboxedFrame) {
    cv::Mat bgr(48, 64, CV_8UC3);
    cv::randu(bgr, 0, 256);
    const RotatedRect rect = detector_->run(bgr);
    EXPECT_EQ(rect.w, 64);
    EXPECT_EQ(rect.h, 64);
    std::vector<float> expected(kDetectorSize * kDetectorSize * 3);
    crop(bgr, letterbox(64, 48), kDetectorSize, cv::BORDER_CONSTANT, expected);
    EXPECT_TRUE(std::ranges::equal(detector_->input(), expected));
    EXPECT_EQ(detector_->raw_boxes().size(), 2016u * 18);
    EXPECT_EQ(detector_->raw_scores().size(), 2016u);
}

// MediaPipe's test photo of two right hands; a black frame has none.
TEST_F(PalmDetectorTest, ScoresAPalmOnlyWhereThereIsOne) {
    const cv::Mat photo = cv::imread((kModels / "right_hands.jpg").string());
    if (photo.empty()) {
        GTEST_SKIP() << "run python/get_models.py";
    }
    EXPECT_GT(max_logit(photo), 0);  // sigmoid > 0.5, the detection threshold
    EXPECT_LT(max_logit(cv::Mat::zeros(480, 640, CV_8UC3)), 0);
}

TEST(PalmDetector, RejectsAnotherModel) {
    const fs::path landmarks = kModels / "hand_landmarks_detector.onnx";
    if (!fs::is_regular_file(landmarks)) {
        GTEST_SKIP() << "run python/convert_models.py";
    }
    EXPECT_THROW(PalmDetector{landmarks}, std::runtime_error);
}

}  // namespace
}  // namespace signstream
