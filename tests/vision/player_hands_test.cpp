#include "signstream/vision/player_hands.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include "golden.h"

namespace signstream {
namespace {

namespace fs = std::filesystem;

// MediaPipe's photo of a man showing both hands, three copies side by side (the
// middle one mirrored), over frames: each player keeps his own two hands, the
// palm detector runs only while a player tracks fewer than two.
TEST(PlayerHands, TracksEachPlayersHandsSearchingPalmsOnlyWhenMissing) {
    const cv::Mat photo = cv::imread((kModels / "male_full_height_hands.jpg").string());
    if (photo.empty() || !fs::is_regular_file(kModels / "pose_detector.onnx")) {
        GTEST_SKIP() << "run signstream.hands.get_models and convert_models (README)";
    }
    cv::Mat mirrored, frame;
    cv::flip(photo, mirrored, 1);
    cv::hconcat(std::vector<cv::Mat>{photo, mirrored, photo}, frame);
    std::vector<Person> poses;
    PoseDetector(kModels / "pose_detector.onnx").detect(frame, poses);
    ASSERT_EQ(poses.size(), 3u);
    std::vector<TrackedPerson> people(3);
    std::vector<int> tiles;
    for (std::size_t i = 0; i < 3; ++i) {
        people[i].pose = poses[i];
        people[i].player = i != 2;  // not a player yet
        tiles.push_back(static_cast<int>(poses[i].keypoints[4]) / photo.cols);
    }
    PlayerHands hands(kModels);
    const auto track = [&](const cv::Mat& image) {
        hands.track(image, people);
        std::vector<std::size_t> out;
        for (std::size_t i = 0; i < 3; ++i) {
            out.push_back(people[i].hands);
            for (std::size_t h = 0; h < people[i].hands; ++h) {  // wrist in his own tile
                EXPECT_EQ(static_cast<int>(people[i].found[h].points[0]) / photo.cols, tiles[i]);
            }
        }
        return out;
    };
    using Counts = std::vector<std::size_t>;
    EXPECT_EQ(track(frame), (Counts{2, 2, 0}));  // a non-player gets no hands
    EXPECT_EQ(hands.palm_runs(), 1u);
    people[2].player = true;
    EXPECT_EQ(track(frame), (Counts{2, 2, 2}));
    EXPECT_EQ(hands.palm_runs(), 2u);
    EXPECT_EQ(track(frame), (Counts{2, 2, 2}));  // all tracked: no palm search
    EXPECT_EQ(hands.palm_runs(), 2u);

    // The left man's held-out hand (141, 515) hidden, then back: the palm search
    // finds his tracked hand on the chest again (dropped) and the held-out one.
    cv::Mat hidden = frame.clone();
    hidden(cv::Rect(70, 445, 140, 140)).setTo(0);
    const std::size_t left = std::find(tiles.begin(), tiles.end(), 0) - tiles.begin();
    Counts one = {2, 2, 2};
    one.at(left) = 1;
    EXPECT_EQ(track(hidden), one);
    EXPECT_EQ(hands.palm_runs(), 2u);
    EXPECT_EQ(track(frame), (Counts{2, 2, 2}));
    EXPECT_EQ(hands.palm_runs(), 3u);

    // The middle man gone: his hands are lost, then searched for.
    cv::Mat gone = frame.clone();
    gone.colRange(photo.cols, 2 * photo.cols).setTo(0);
    const std::size_t middle = std::find(tiles.begin(), tiles.end(), 1) - tiles.begin();
    Counts expected = {2, 2, 2};
    expected.at(middle) = 0;
    EXPECT_EQ(track(gone), expected);
    EXPECT_EQ(hands.palm_runs(), 3u);
    EXPECT_EQ(track(gone), expected);
    EXPECT_EQ(hands.palm_runs(), 4u);

    // A tracked hand the palm search misses (the right man's crop moved off the
    // frame) stays his.
    const std::size_t right = std::find(tiles.begin(), tiles.end(), 2) - tiles.begin();
    people[right].hands = 1;
    for (std::size_t k = 1; k < people[right].pose.keypoints.size(); k += 2) {
        people[right].pose.keypoints[k] += 4.0f * frame.rows;
    }
    expected.at(right) = 1;
    EXPECT_EQ(track(gone), expected);
}

}  // namespace
}  // namespace signstream
