#include "signstream/pipeline/extract.h"

#include <gtest/gtest.h>

#include <cmath>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/videoio.hpp>

#include "golden.h"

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

// python/tests/golden: track_slots, the Python tracker's frames on the
// golden_take() of each photo in turn. A take's frames must match the golden's
// from frame `first` on: presence exact, landmarks within 0.5 px mean per hand
// (hand_tracker_test).
void expect_golden(const std::vector<float>& frames, std::size_t first) {
    static const NpyArray expected = golden("track_slots.npy");
    for (std::size_t t = 0; t < frames.size() / kFrameFloats; ++t) {
        const std::size_t f = first + t;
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

// Both takes through one tracker: extract_take must reset it.
TEST(ExtractTake, MatchesPythonGoldenFrames) {
    const std::vector<cv::Mat> photos = golden_photos();
    if (photos.empty() || !fs::is_regular_file(kModels / "hand_detector.onnx")) {
        GTEST_SKIP() << "run signstream.hands.get_models and convert_models (README)";
    }
    HandTracker tracker(kModels);
    std::vector<float> frames;
    std::size_t first = 0;
    for (std::size_t p = 0; p < photos.size(); ++p) {
        const std::string path = write_take(photos[p], "extract_" + std::to_string(p));
        extract_take(path, 1, tracker, frames);
        fs::remove(path);
        const std::size_t length = golden_take(photos[p]).size();
        ASSERT_EQ(frames.size(), length * kFrameFloats);
        expect_golden(frames, first);
        first += length;
    }
    EXPECT_EQ(first, golden("track_slots.npy").shape.at(0));
    EXPECT_EQ(tracker.detector_runs(), 8u);  // 4 per take, as the golden
}

// More takes than workers, the photos alternating: each take's frames come
// from its own video and a tracker that only saw that take.
TEST(ExtractTakes, EveryTakeMatchesPythonGolden) {
    const std::vector<cv::Mat> photos = golden_photos();
    if (photos.empty() || !fs::is_regular_file(kModels / "hand_detector.onnx")) {
        GTEST_SKIP() << "run signstream.hands.get_models and convert_models (README)";
    }
    std::vector<std::string> paths;
    for (std::size_t p = 0; p < photos.size(); ++p) {
        paths.push_back(write_take(photos[p], "extract_takes_" + std::to_string(p)));
    }
    std::vector<Take> takes;
    for (int i = 0; i < 2 * worker_count() + 1; ++i) {
        takes.push_back({std::to_string(i), paths[i % 2]});
    }
    std::vector<int> calls(takes.size());
    extract_takes(takes, 1, kModels, [&](const Take& take, const std::vector<float>& frames) {
        const int i = std::stoi(take.id);
        ++calls[i];
        ASSERT_EQ(frames.size(), golden_take(photos[i % 2]).size() * kFrameFloats);
        expect_golden(frames, i % 2 * golden_take(photos[0]).size());
    });
    for (const std::string& path : paths) {
        fs::remove(path);
    }
    EXPECT_EQ(calls, std::vector<int>(takes.size(), 1));
    const std::vector<Take> missing = {{"0", paths[0] + ".missing"}};
    EXPECT_THROW(extract_takes(missing, 1, kModels, [](const Take&, const std::vector<float>&) {}),
                 std::runtime_error);  // on the caller's thread, not std::terminate
}

TEST(ExtractTake, KeepsEveryStrideFrame) {
    const std::vector<cv::Mat> photos = golden_photos();
    if (photos.empty() || !fs::is_regular_file(kModels / "hand_detector.onnx")) {
        GTEST_SKIP() << "run signstream.hands.get_models and convert_models (README)";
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
