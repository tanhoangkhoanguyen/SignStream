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

void expect_anchor(const Anchor& a, float x, float y) {
    EXPECT_FLOAT_EQ(a.x, x);
    EXPECT_FLOAT_EQ(a.y, y);
}

TEST(SsdAnchors, CountMatchesTheModel) { EXPECT_EQ(ssd_anchors().size(), 2016u); }

TEST(SsdAnchors, Layout) {
    const std::vector<Anchor> a = ssd_anchors();
    // Stride 8: 24x24 cells, 2 anchors each; cells row by row, x fastest.
    for (int i : {0, 1}) {
        expect_anchor(a[i], 0.5f / 24, 0.5f / 24);
        expect_anchor(a[2 + i], 1.5f / 24, 0.5f / 24);
    }
    expect_anchor(a[2 * 24], 0.5f / 24, 1.5f / 24);  // second row
    expect_anchor(a[1151], 23.5f / 24, 23.5f / 24);
    // Three stride-16 layers merged: 12x12 cells, 6 anchors each.
    for (int i = 1152; i < 1158; ++i) {
        expect_anchor(a[i], 0.5f / 12, 0.5f / 12);
    }
    expect_anchor(a[1158], 1.5f / 12, 0.5f / 12);
    expect_anchor(a.back(), 11.5f / 12, 11.5f / 12);
}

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
