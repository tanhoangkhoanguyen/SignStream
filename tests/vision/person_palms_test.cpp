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

// A person standing at x (shoulders y 100, hips y 300), or leaning: hips at hip_x.
Person standing(float x, float hip_x) { return {{}, {hip_x, 300, 0, 0, x, 100, x, 40}, 0.9f}; }

// A 20 px palm centered on (x, y).
Palm palm_at(float x, float y) { return {{x - 10, y - 10, x + 10, y + 10}, {}, 0.9f}; }

std::vector<std::size_t> owners(const std::vector<PersonPalm>& palms) {
    std::vector<std::size_t> out;
    for (const PersonPalm& p : palms) {
        out.push_back(p.person);
    }
    return out;
}

TEST(DropSharedPalms, AHandInTwoCropsStaysWithTheNearerBodyAxis) {
    const std::vector<Person> people = {standing(100, 100), standing(300, 300)};
    std::vector<PersonPalm> palms = {
        {0, palm_at(180, 200)}, {0, palm_at(240, 200)}, {0, palm_at(60, 200)},
        {1, palm_at(182, 200)},  // person 0's hand at x 180, also in person 1's crop
        {1, palm_at(240, 200)},  // person 1's hand, also in person 0's crop
        {1, palm_at(70, 200)},   // IoU 0.33 with person 0's hand at 60: dropped
        {1, palm_at(340, 200)}};
    drop_shared_palms(people, palms);
    EXPECT_EQ(owners(palms), (std::vector<std::size_t>{0, 1, 0, 1}));
    EXPECT_EQ(palms[0].palm.box[0], 170);  // the kept palm is its own person's
    EXPECT_EQ(palms[1].palm.box[0], 230);
}

// Palms 11 px apart (IoU 0.29) are two hands, as for the palm detector NMS; so
// are one person's palms, which weighted NMS can leave overlapping more.
TEST(DropSharedPalms, KeepsHandsOverlappingLessThanTheNmsAndOnePersonsHands) {
    const std::vector<Person> people = {standing(100, 100), standing(300, 300)};
    std::vector<PersonPalm> palms = {{0, palm_at(190, 200)}, {1, palm_at(201, 200)},
                                     {1, palm_at(300, 200)}, {1, palm_at(304, 200)}};
    drop_shared_palms(people, palms);
    EXPECT_EQ(owners(palms), (std::vector<std::size_t>{0, 1, 1, 1}));
}

// Distance to the body axis, not to the shoulders: person 1 leans toward the
// hand (hips under it), so it is nearer person 1 though 100 px from both
// people's shoulders.
TEST(DropSharedPalms, MeasuresToTheBodyAxis) {
    const std::vector<Person> people = {standing(100, 100), standing(300, 200)};
    std::vector<PersonPalm> palms = {{0, palm_at(200, 100)}, {1, palm_at(200, 100)}};
    drop_shared_palms(people, palms);
    EXPECT_EQ(owners(palms), std::vector<std::size_t>{1});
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
    PoseDetector pose(kModels / "pose_detector.onnx");
    pose.detect(frame, people);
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

    // The man alone given twice, the copy 50 px right: both crops hold the hand
    // on his chest (x 360), kept once, by the nearer axis (his at x ~325, the
    // copy's at ~375).
    std::vector<Person> twice;
    pose.detect(photo, twice);
    ASSERT_EQ(twice.size(), 1u);
    twice.push_back(twice[0]);
    for (std::size_t j = 0; j < twice[1].keypoints.size(); j += 2) {
        twice[1].keypoints[j] += 50;
    }
    detector.detect(photo, twice, palms);
    ASSERT_EQ(palms.size(), 2u);
    for (const PersonPalm& p : palms) {
        const float x = (p.palm.box[0] + p.palm.box[2]) / 2;
        EXPECT_EQ(p.person, x > 300 ? 1u : 0u) << x;
    }

    detector.detect(frame, {}, palms);
    EXPECT_TRUE(palms.empty());
    people.resize(kMaxPlayers + 1, people[0]);
    EXPECT_THROW(detector.detect(frame, people, palms), std::out_of_range);
}

}  // namespace
}  // namespace signstream
