#include "signstream/vision/person_palms.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <stdexcept>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include "signstream/vision/person_tracker.h"
#include "golden.h"

namespace signstream {
namespace {

namespace fs = std::filesystem;

TEST(HandCrop, BelowTheShouldersSizedByTheUpperBody) {
    // Hips (100, 300), shoulders (100, 100), upper-body radius 50.
    const Person person{{}, {100, 300, 0, 0, 100, 100, 130, 60}, 0.9f};
    const RotatedRect crop = hand_crop(person);
    EXPECT_FLOAT_EQ(crop.cx, 100);
    EXPECT_FLOAT_EQ(crop.cy, 160);
    EXPECT_FLOAT_EQ(crop.w, 80);
    EXPECT_FLOAT_EQ(crop.h, 80);
    EXPECT_EQ(crop.rotation, 0);
}

// MediaPipe's photo of a man showing both hands, three copies side by side,
// the middle one mirrored: the palm detector finds no hand on the whole frame
// (measured), both of each man in his crop.
TEST(PersonPalmDetector, FindsEachPersonsHandsInHisCrop) {
    const cv::Mat photo = cv::imread((kModels / "male_full_height_hands.jpg").string());
    if (photo.empty() || !fs::is_regular_file(kModels / "pose_detector.onnx")) {
        GTEST_SKIP() << "run signstream.hands.get_models and convert_models (README)";
    }
    cv::Mat frame;
    cv::Mat mirrored;
    cv::flip(photo, mirrored, 1);
    cv::hconcat(std::vector<cv::Mat>{photo, mirrored, photo}, frame);
    std::vector<Person> people;
    PoseDetector(kModels / "pose_detector.onnx").detect(frame, people);
    ASSERT_EQ(people.size(), 3u);

    PersonPalmDetector detector(kModels);
    std::vector<PersonPalm> palms;
    detector.detect(frame, people, palms);
    ASSERT_EQ(palms.size(), 6u);
    for (std::size_t k = 0; k < people.size(); ++k) {
        const int tile = static_cast<int>(people[k].keypoints[4]) / photo.cols;
        std::vector<cv::Point2f> centers;  // in the photo
        for (const PersonPalm& p : palms) {
            if (p.person == k) {
                const auto& b = p.palm.box;
                const float x = (b[0] + b[2]) / 2 - tile * photo.cols;
                centers.emplace_back(tile == 1 ? photo.cols - x : x, (b[1] + b[3]) / 2);
            }
        }
        ASSERT_EQ(centers.size(), 2u) << "person " << k;
        std::ranges::sort(centers, {}, &cv::Point2f::x);
        // Palm detector on the photo alone: held out (141, 515), on the chest (360, 399).
        EXPECT_NEAR(centers[0].x, 141, 20) << "person " << k;
        EXPECT_NEAR(centers[0].y, 515, 20) << "person " << k;
        EXPECT_NEAR(centers[1].x, 360, 20) << "person " << k;
        EXPECT_NEAR(centers[1].y, 399, 20) << "person " << k;
    }

    detector.detect(frame, {}, palms);
    EXPECT_TRUE(palms.empty());
    people.resize(kMaxPlayers + 1, people[0]);
    EXPECT_THROW(detector.detect(frame, people, palms), std::out_of_range);
}

}  // namespace
}  // namespace signstream
