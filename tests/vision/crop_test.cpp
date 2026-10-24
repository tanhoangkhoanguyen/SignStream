#include "signstream/vision/crop.h"

#include <gtest/gtest.h>

#include <fstream>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include "signstream/io/npy.h"

namespace signstream {
namespace {

std::vector<float> run(const cv::Mat& bgr, const RotatedRect& rect, int size,
                       int border = cv::BORDER_CONSTANT) {
    std::vector<float> out(static_cast<std::size_t>(size) * size * 3);
    crop(bgr, rect, size, border, out);
    return out;
}

TEST(Crop, WholeImageIsTheImageInRgb) {
    cv::Mat bgr(16, 16, CV_8UC3);
    cv::randu(bgr, 0, 256);
    cv::Mat rgb;
    cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
    const std::vector<float> out = run(bgr, {8, 8, 16, 16}, 16);
    for (std::size_t i = 0; i < out.size(); ++i) {
        ASSERT_EQ(out[i], rgb.data[i] / 255.0f) << i;
    }
}

TEST(Crop, LetterboxPadsTheShortSideWithZerosOnBothEnds) {
    const RotatedRect rect = letterbox(8, 4);  // landscape 8x4
    EXPECT_EQ(rect.cx, 4);
    EXPECT_EQ(rect.cy, 2);
    EXPECT_EQ(rect.w, 8);
    EXPECT_EQ(rect.h, 8);
    const std::vector<float> out = run(cv::Mat(4, 8, CV_8UC3, cv::Scalar::all(255)), rect, 8);
    for (std::size_t i = 0; i < out.size(); ++i) {
        const std::size_t row = i / (8 * 3);
        ASSERT_EQ(out[i], row >= 2 && row < 6 ? 1.0f : 0.0f) << "row " << row;
    }
}

TEST(Crop, RotationTurnsAHandPointingRightUpright) {
    // A bright marker right of center (the fingers of a hand pointing right).
    cv::Mat bgr = cv::Mat::zeros(16, 16, CV_8UC3);
    bgr(cv::Rect(12, 7, 3, 2)).setTo(cv::Scalar::all(255));
    const std::vector<float> out = run(bgr, {8, 8, 16, 16, std::numbers::pi_v<float> / 2}, 16);
    int bright = 0;
    for (int y = 0; y < 16; ++y) {
        for (int x = 0; x < 16; ++x) {
            if (out[(y * 16 + x) * 3] > 0.5f) {
                ++bright;
                EXPECT_LT(y, 5);  // now above center
                EXPECT_TRUE(x >= 6 && x <= 9) << x;
            }
        }
    }
    EXPECT_GT(bright, 0);
}

TEST(Crop, ResamplesBilinearly) {
    cv::Mat bgr = cv::Mat::zeros(2, 2, CV_8UC3);
    bgr.col(1).setTo(cv::Scalar::all(255));  // black | white
    const std::vector<float> out = run(bgr, {1, 1, 2, 2}, 8);
    bool blended = false;
    for (int x = 0; x < 8; ++x) {
        const float v = out[(4 * 8 + x) * 3];
        blended |= v > 0 && v < 1;
    }
    EXPECT_TRUE(blended);  // across the edge, not nearest
}

TEST(Crop, BorderReplicateExtendsEdgePixels) {
    const std::vector<float> out =
        run(cv::Mat(4, 4, CV_8UC3, cv::Scalar::all(200)), {2, 2, 8, 8}, 8, cv::BORDER_REPLICATE);
    for (const float v : out) {
        ASSERT_NEAR(v, 200 / 255.0f, 1e-6f);  // no black padding
    }
}

TEST(Crop, RejectsBadInput) {
    std::vector<float> out(8 * 8 * 3);
    EXPECT_THROW(crop(cv::Mat::zeros(4, 4, CV_8UC3), {2, 2, 4, 4}, 7, cv::BORDER_CONSTANT, out),
                 std::invalid_argument);
    EXPECT_THROW(crop(cv::Mat::zeros(4, 4, CV_8UC1), {2, 2, 4, 4}, 8, cv::BORDER_CONSTANT, out),
                 std::invalid_argument);
}

// The crop's corners (u, v in {0, 1}) map back to the rect corners crop() warps
// from, in its order: bottom-left, top-left, top-right, bottom-right.
TEST(ToImage, InvertsCrop) {
    const RotatedRect rect = {30, 34, 40, 24, 0.7f};
    cv::Point2f corners[4];
    cv::RotatedRect({rect.cx, rect.cy}, {rect.w, rect.h}, rect.rotation * 180 / std::numbers::pi_v<float>)
        .points(corners);
    const float uv[4][2] = {{0, 1}, {0, 0}, {1, 0}, {1, 1}};
    for (int i = 0; i < 4; ++i) {
        const cv::Point2f p = to_image(uv[i][0], uv[i][1], rect);
        EXPECT_NEAR(p.x, corners[i].x, 1e-3) << i;
        EXPECT_NEAR(p.y, corners[i].y, 1e-3) << i;
    }
}

// python/tests/golden: hands_onnx.crop of a letterbox and of a rotated ROI
// partly outside the image (replicate border). Exact with the same OpenCV
// version on both sides (requirements.txt); #55 asks for < 1e-3.
TEST(Crop, MatchesPythonGolden) {
    const auto load = [](const char* name) {
        std::ifstream in(std::string(SIGNSTREAM_SOURCE_DIR "/python/tests/golden/") + name,
                         std::ios::binary);
        return read_npy(in);
    };
    const NpyArray in = load("crop_in.npy"), expected = load("crop_out.npy");
    ASSERT_EQ(in.shape, (std::vector<std::size_t>{48, 64, 3}));
    ASSERT_EQ(expected.shape, (std::vector<std::size_t>{2, 32, 32, 3}));
    cv::Mat rgb, bgr;
    cv::Mat(48, 64, CV_32FC3, const_cast<float*>(in.data.data())).convertTo(rgb, CV_8UC3);
    cv::cvtColor(rgb, bgr, cv::COLOR_RGB2BGR);
    const RotatedRect rects[] = {letterbox(64, 48), {50, 20, 40, 30, 0.7f}};
    const int borders[] = {cv::BORDER_CONSTANT, cv::BORDER_REPLICATE};
    for (int c = 0; c < 2; ++c) {
        const std::vector<float> out = run(bgr, rects[c], 32, borders[c]);
        for (std::size_t i = 0; i < out.size(); ++i) {
            ASSERT_NEAR(out[i], expected.data[c * out.size() + i], 1e-6)
                << "case " << c << " i " << i;
        }
    }
}

}  // namespace
}  // namespace signstream
