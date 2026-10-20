#include "core/palm_detector.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include "core/npy.h"
#include "core/roi.h"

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

constexpr std::size_t kRow = 4 + 2 * kPalmKeypoints;

// One detector row: box x, y, w, h in detector pixels, keypoint k at k * (kx, ky).
void add_row(std::vector<float>& boxes, float x, float y, float w, float h, float kx = 0, float ky = 0) {
    boxes.insert(boxes.end(), {x, y, w, h});
    for (int k = 0; k < kPalmKeypoints; ++k) {
        boxes.insert(boxes.end(), {k * kx, k * ky});
    }
}

TEST(DecodePalms, MapsBoxAndKeypointsToFramePixels) {
    std::vector<float> boxes;
    add_row(boxes, 19.2f, -9.6f, 96, 48, 19.2f, -9.6f);  // 0.1, -0.05, 0.5, 0.25 of 192
    const std::vector<Anchor> anchors = {{0.25f, 0.75f}};
    std::vector<Palm> out;
    // 640x480 letterboxed: x = 640 * v, y = 640 * v - 80.
    decode_palms(boxes, std::vector<float>{0}, anchors, letterbox(640, 480), 0.5f, out);
    ASSERT_EQ(out.size(), 1u);  // sigmoid(0) = 0.5 >= min_score
    const std::array<float, 4> box = {64, 288, 384, 448};  // center (0.35, 0.7) +- (0.25, 0.125)
    for (int j = 0; j < 4; ++j) {
        EXPECT_NEAR(out[0].box[j], box[j], 1e-3) << j;
    }
    for (int k = 0; k < kPalmKeypoints; ++k) {
        EXPECT_NEAR(out[0].keypoints[2 * k], 160 + 64 * k, 1e-3) << k;
        EXPECT_NEAR(out[0].keypoints[2 * k + 1], 400 - 32 * k, 1e-3) << k;
    }
    EXPECT_FLOAT_EQ(out[0].score, 0.5f);
}

TEST(DecodePalms, KeepsScoresAtLeastMinScoreAndNonNegativeSizesInOrder) {
    std::vector<float> boxes;
    add_row(boxes, 0, 0, 0, 10);   // zero width: kept
    add_row(boxes, 0, 0, 10, 10);  // score below
    add_row(boxes, 0, 0, -1, 10);  // negative width
    add_row(boxes, 0, 0, 10, -1);  // negative height
    add_row(boxes, 0, 0, 10, 0);   // zero height: kept
    const std::vector<float> logits = {std::log(3.0f), -0.1f, 2, 2, 1};
    const std::vector<Anchor> anchors(5, {0.5f, 0.5f});
    std::vector<Palm> out(3);  // replaced, not appended to
    decode_palms(boxes, logits, anchors, letterbox(640, 480), 0.5f, out);
    ASSERT_EQ(out.size(), 2u);
    EXPECT_FLOAT_EQ(out[0].score, 0.75f);
    EXPECT_FLOAT_EQ(out[1].score, 1 / (1 + std::exp(-1.0f)));
}

// MediaPipe clips logits to +-100: sigmoid(-1000) is sigmoid(-100) > 0, not 0.
TEST(DecodePalms, ClipsLogits) {
    std::vector<float> boxes;
    add_row(boxes, 0, 0, 10, 10);
    add_row(boxes, 0, 0, 10, 10);
    const std::vector<Anchor> anchors(2, {0.5f, 0.5f});
    std::vector<Palm> out;
    decode_palms(boxes, std::vector<float>{1000, -1000}, anchors, letterbox(640, 480), 0, out);
    ASSERT_EQ(out.size(), 2u);
    EXPECT_EQ(out[0].score, 1);
    EXPECT_GT(out[1].score, 0);
}

TEST(DecodePalms, RejectsOutputsNotMatchingTheAnchors) {
    const std::vector<Anchor> anchors(2, {0.5f, 0.5f});
    const std::vector<float> boxes(2 * kRow), scores(2);
    std::vector<Palm> out;
    const RotatedRect rect = letterbox(640, 480);
    EXPECT_THROW(decode_palms(boxes, std::span(scores).first(1), anchors, rect, 0.5f, out),
                 std::invalid_argument);
    EXPECT_THROW(decode_palms(std::span(boxes).first(kRow), scores, anchors, rect, 0.5f, out),
                 std::invalid_argument);
}

// A palm with all keypoints at (xmin, xmin).
Palm palm(float score, const std::array<float, 4>& box) {
    Palm p{box, {}, score};
    p.keypoints.fill(box[0]);
    return p;
}

std::vector<float> scores(const std::vector<Palm>& palms) {
    std::vector<float> out;
    for (const Palm& p : palms) {
        out.push_back(p.score);
    }
    return out;
}

TEST(WeightedNms, MergesOverlapsWeightedByScoreBestFirst) {
    std::vector<Palm> palms = {palm(0.6f, {1, 1, 11, 11}),  // IoU 81/119 with the best
                               palm(0.8f, {100, 100, 110, 110}),
                               palm(0.9f, {0, 0, 10, 10})};
    weighted_nms(palms, 3);
    ASSERT_EQ(scores(palms), (std::vector<float>{0.9f, 0.8f}));  // best's score
    // (0.9 * 0 + 0.6 * 1) / 1.5 = 0.4
    const std::array<float, 4> box = {0.4f, 0.4f, 10.4f, 10.4f};
    for (int j = 0; j < 4; ++j) {
        EXPECT_FLOAT_EQ(palms[0].box[j], box[j]) << j;
    }
    for (float v : palms[0].keypoints) {
        EXPECT_FLOAT_EQ(v, 0.4f);
    }
    EXPECT_EQ(palms[1].box, (std::array<float, 4>{100, 100, 110, 110}));
}

TEST(WeightedNms, MergesOnlyAboveTheIouThreshold) {
    std::vector<Palm> palms = {palm(0.9f, {0, 0, 10, 10}),
                               palm(0.8f, {0, 0, 3, 10}),     // IoU 0.3: kept apart
                               palm(0.7f, {0, 0, 3.5f, 10})};  // IoU 0.35: merged
    weighted_nms(palms, 3);
    ASSERT_EQ(scores(palms), (std::vector<float>{0.9f, 0.8f}));
    EXPECT_FLOAT_EQ(palms[0].box[2], (0.9f * 10 + 0.7f * 3.5f) / 1.6f);
}

// A zero-area box overlaps nothing, not even itself; MediaPipe stops there.
TEST(WeightedNms, StopsAtAZeroAreaBestPalm) {
    std::vector<Palm> palms = {palm(0.8f, {0, 0, 10, 10}), palm(0.9f, {5, 0, 5, 10})};
    weighted_nms(palms, 2);
    ASSERT_EQ(scores(palms), (std::vector<float>{0.9f}));
    EXPECT_EQ(palms[0].box, (std::array<float, 4>{5, 0, 5, 10}));
}

TEST(WeightedNms, KeepsAtMostMaxPalms) {
    // Apart along both axes: no negative overlap width x height counted as area.
    std::vector<Palm> palms = {palm(0.7f, {0, 0, 10, 10}), palm(0.9f, {20, 20, 30, 30}),
                               palm(0.8f, {40, 40, 50, 50})};
    weighted_nms(palms, 2);
    EXPECT_EQ(scores(palms), (std::vector<float>{0.9f, 0.8f}));
    palms.clear();
    weighted_nms(palms, 2);
    EXPECT_TRUE(palms.empty());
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

// The frames python/tests/golden/make_golden.py makes: flips, quarter turns, halves.
std::vector<cv::Mat> transforms(const cv::Mat& image) {
    const int w = image.cols, h = image.rows;
    std::vector<cv::Mat> out(6);
    out[0] = image;
    cv::flip(image, out[1], 1);
    cv::flip(image, out[2], 0);
    cv::rotate(image, out[3], cv::ROTATE_90_CLOCKWISE);
    cv::rotate(image, out[4], cv::ROTATE_180);
    cv::rotate(image, out[5], cv::ROTATE_90_COUNTERCLOCKWISE);
    for (const cv::Rect half : {cv::Rect(0, 0, w / 2, h), cv::Rect(w / 2, 0, w - w / 2, h),
                                cv::Rect(0, 0, w, h / 2), cv::Rect(0, h / 2, w, h - h / 2)}) {
        out.push_back(image(half));
    }
    return out;
}

NpyArray golden(const std::string& name) {
    std::ifstream in(std::string(SIGNSTREAM_SOURCE_DIR "/python/tests/golden/") + name,
                     std::ios::binary);
    return read_npy(in);
}

// One step's golden: rows of box, keypoints, score; the palm count per frame.
struct GoldenPalms {
    explicit GoldenPalms(const std::string& step)
        : rows(golden(step + "_out.npy")), counts(golden(step + "_count.npy")) {}

    void expect(const std::vector<Palm>& palms, std::size_t frame) {
        ASSERT_EQ(palms.size(), counts.data.at(frame)) << "frame " << frame;
        for (const Palm& palm : palms) {
            const float* e = &rows.data.at(row++ * (kRow + 1));
            for (std::size_t j = 0; j < 4; ++j) {
                EXPECT_NEAR(palm.box[j], e[j], 1e-3) << "frame " << frame;
            }
            for (std::size_t j = 0; j < palm.keypoints.size(); ++j) {
                EXPECT_NEAR(palm.keypoints[j], e[4 + j], 1e-3) << "frame " << frame;
            }
            EXPECT_NEAR(palm.score, e[kRow], 1e-6) << "frame " << frame;
        }
    }

    NpyArray rows, counts;
    std::size_t row = 0;
};

// Mean |a - b| in 0-255 levels of the landmark crops of two ROIs.
double crop_diff(const cv::Mat& bgr, const RotatedRect& a, const RotatedRect& b) {
    constexpr int kSize = 224;  // landmark model input
    std::vector<float> ca(kSize * kSize * 3), cb(ca.size());
    crop(bgr, a, kSize, cv::BORDER_REPLICATE, ca);
    crop(bgr, b, kSize, cv::BORDER_REPLICATE, cb);
    double sum = 0;
    for (std::size_t i = 0; i < ca.size(); ++i) {
        sum += std::abs(ca[i] - cb[i]);
    }
    return 255 * sum / ca.size();
}

// python/tests/golden: hands_onnx.decode_palms, then weighted_nms (12 frames with
// two hands), mapped by to_image, then palm_roi, on 20 frames. #56 and #57 ask
// for 1 px: decode is exact, NMS within 1e-4 px (C++ averages in pixels, Python
// in [0, 1]). #18 asks for a mean crop diff < 2 levels. crop() matches Python
// for the same rect (crop_test), so the ROIs' crops are compared here.
TEST_F(PalmDetectorTest, PipelineMatchesPythonGolden) {
    GoldenPalms decoded("palms"), merged("nms");
    const NpyArray rois = golden("rois_out.npy");
    const std::vector<Anchor> anchors = ssd_anchors();
    std::vector<Palm> palms;
    std::size_t frame = 0, roi = 0;
    double max_crop_diff = 0;
    for (const char* name : {"left_hands.jpg", "right_hands.jpg"}) {  // sorted, as Python
        const cv::Mat photo = cv::imread((kModels / name).string());
        if (photo.empty()) {
            GTEST_SKIP() << "run python/get_models.py";
        }
        for (const cv::Mat& image : transforms(photo)) {
            decode_palms(detector_->raw_boxes(), detector_->raw_scores(), anchors,
                         detector_->run(image), 0.5f, palms);
            decoded.expect(palms, frame);
            weighted_nms(palms, palms.size());  // all, as the golden
            merged.expect(palms, frame);
            for (const Palm& palm : palms) {
                const float* e = &rois.data.at(roi++ * 5);
                const RotatedRect expected = {e[0], e[1], e[2], e[3], e[4]};
                const RotatedRect actual = palm_roi(palm);
                EXPECT_NEAR(actual.cx, expected.cx, 1e-2) << "frame " << frame;
                EXPECT_NEAR(actual.cy, expected.cy, 1e-2) << "frame " << frame;
                EXPECT_NEAR(actual.w, expected.w, 1e-2) << "frame " << frame;
                EXPECT_NEAR(actual.rotation, expected.rotation, 1e-5) << "frame " << frame;
                max_crop_diff = std::max(max_crop_diff, crop_diff(image, actual, expected));
            }
            ++frame;
        }
    }
    EXPECT_EQ(frame, decoded.counts.data.size());
    EXPECT_EQ(decoded.row, decoded.rows.shape.at(0));
    EXPECT_EQ(merged.row, merged.rows.shape.at(0));
    EXPECT_EQ(roi, rois.shape.at(0));
    EXPECT_LT(max_crop_diff, 2);
    RecordProperty("max_crop_diff", std::to_string(max_crop_diff));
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
