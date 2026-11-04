#include "signstream/vision/pose_detector.h"

#include <gtest/gtest.h>

#include <filesystem>
#include <stdexcept>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include "golden.h"

namespace signstream {
namespace {

namespace fs = std::filesystem;

// python/tests/golden: make_golden.py's pose_golden() on pose_frames(), the
// transforms of pose.jpg and three people side by side. Same input and model
// as Python, so within 1e-3 px as the palm golden.
TEST(PoseDetector, MatchesPythonGolden) {
    const cv::Mat photo = cv::imread((kModels / "pose.jpg").string());
    if (photo.empty() || !fs::is_regular_file(kModels / "pose_detector.onnx")) {
        GTEST_SKIP() << "run signstream.hands.get_models and convert_models (README)";
    }
    std::vector<cv::Mat> frames;
    golden_transforms(photo, frames);
    const cv::Mat man = photo(cv::Rect(380, 230, 240, 437));
    cv::hconcat(std::vector<cv::Mat>{man, man, man}, frames.emplace_back());

    PoseDetector detector(kModels / "pose_detector.onnx");
    const NpyArray rows = golden("people_out.npy"), counts = golden("people_count.npy");
    ASSERT_EQ(frames.size(), counts.data.size());
    std::vector<Person> people;
    std::size_t row = 0;
    for (std::size_t f = 0; f < frames.size(); ++f) {
        detector.detect(frames[f], people);
        ASSERT_EQ(people.size(), counts.data[f]) << "frame " << f;
        for (const Person& p : people) {
            const float* e = &rows.data.at(row++ * 13);
            for (std::size_t j = 0; j < 4; ++j) {
                EXPECT_NEAR(p.box[j], e[j], 1e-3) << "frame " << f;
            }
            for (std::size_t j = 0; j < 8; ++j) {
                EXPECT_NEAR(p.keypoints[j], e[4 + j], 1e-3) << "frame " << f;
            }
            EXPECT_NEAR(p.score, e[12], 1e-6) << "frame " << f;
        }
    }
    EXPECT_EQ(row, rows.shape.at(0));
}

TEST(PoseDetector, RejectsAnotherModel) {
    const fs::path palm = kModels / "hand_detector.onnx";
    if (!fs::is_regular_file(palm)) {
        GTEST_SKIP() << "run signstream.hands.convert_models (README)";
    }
    EXPECT_THROW(PoseDetector{palm}, std::runtime_error);
}

}  // namespace
}  // namespace signstream
