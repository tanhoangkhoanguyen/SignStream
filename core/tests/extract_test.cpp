#include "core/extract.h"

#include <gtest/gtest.h>

#include <cmath>
#include <filesystem>
#include <string>
#include <vector>

#include <opencv2/videoio.hpp>

#include "core/tests/golden.h"

namespace signstream {
namespace {

namespace fs = std::filesystem;

// golden_take() of a photo as a lossless HuffYUV video (the recorder's codec).
std::string write_take(const cv::Mat& photo, const std::string& name) {
    const std::string path = (fs::temp_directory_path() / ("signstream_" + name + ".avi")).string();
    cv::VideoWriter writer(path, cv::CAP_FFMPEG, cv::VideoWriter::fourcc('H', 'F', 'Y', 'U'), 30,
                           photo.size());
    for (const cv::Mat& frame : golden_take(photo)) {
        writer.write(frame);
    }
    return path;
}

// python/tests/golden: track_slots, the Python tracker's frames on the same
// takes. Both takes through one tracker: extract_take must reset it. Presence
// exact; landmarks within 0.5 px mean per hand (hand_tracker_test).
TEST(ExtractTake, MatchesPythonGoldenFrames) {
    const std::vector<cv::Mat> photos = golden_photos();
    if (photos.empty() || !fs::is_regular_file(kModels / "hand_detector.onnx")) {
        GTEST_SKIP() << "run python/get_models.py and python/convert_models.py";
    }
    const NpyArray expected = golden("track_slots.npy");
    HandTracker tracker(kModels);
    std::vector<float> frames;
    std::size_t f = 0;
    for (std::size_t p = 0; p < photos.size(); ++p) {
        const std::string path = write_take(photos[p], "extract_" + std::to_string(p));
        extract_take(path, 1, tracker, frames);
        fs::remove(path);
        ASSERT_EQ(frames.size(), golden_take(photos[p]).size() * kFrameFloats);
        for (std::size_t t = 0; t < frames.size() / kFrameFloats; ++t, ++f) {
            for (std::size_t slot = 0; slot < 2; ++slot) {
                const float* got = &frames[t * kFrameFloats + slot * kHandFloats];
                const float* e = &expected.data.at(f * kFrameFloats + slot * kHandFloats);
                double error = 0;
                for (std::size_t j = 0; j < kHandFloats; j += kChannels) {
                    ASSERT_EQ(got[j + 3], e[j + 3]) << "frame " << f;  // presence
                    for (std::size_t c = 0; c < 3; ++c) {
                        error += std::abs(got[j + c] - e[j + c]);
                    }
                }
                EXPECT_LT(error / (kLandmarks * 3), 0.5) << "frame " << f << " slot " << slot;
            }
        }
    }
    EXPECT_EQ(f, expected.shape.at(0));
    EXPECT_EQ(tracker.detector_runs(), 8u);  // 4 per take, as the golden
}

TEST(ExtractTake, KeepsEveryStrideFrame) {
    const std::vector<cv::Mat> photos = golden_photos();
    if (photos.empty() || !fs::is_regular_file(kModels / "hand_detector.onnx")) {
        GTEST_SKIP() << "run python/get_models.py and python/convert_models.py";
    }
    HandTracker tracker(kModels);
    std::vector<float> frames;
    const std::string path = write_take(photos[0], "extract_stride");
    StageTimes times;
    extract_take(path, 4, tracker, frames, &times);
    fs::remove(path);
    EXPECT_EQ(frames.size(), 4 * kFrameFloats);  // frames 0, 4, 8, 12 of 15
    for (const StageTimes::Stage s : {StageTimes::kDecode, StageTimes::kPalm, StageTimes::kLandmark}) {
        EXPECT_GT(times.seconds(s), 0) << "stage " << s;  // --profile sees every stage
    }
}

}  // namespace
}  // namespace signstream
