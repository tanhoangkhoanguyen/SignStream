#include "signstream/vision/roi.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <numbers>
#include <utility>
#include <vector>

#include "golden.h"

namespace signstream {
namespace {

constexpr float kPi = std::numbers::pi_v<float>;

void expect_rect(const RotatedRect& r, const RotatedRect& e) {
    EXPECT_NEAR(r.cx, e.cx, 1e-4);
    EXPECT_NEAR(r.cy, e.cy, 1e-4);
    EXPECT_NEAR(r.w, e.w, 1e-4);
    EXPECT_NEAR(r.h, e.h, 1e-4);
    EXPECT_NEAR(r.rotation, e.rotation, 1e-5);
}

TEST(NormalizeRadians, WrapsIntoHalfOpenPiRange) {
    EXPECT_FLOAT_EQ(normalize_radians(0), 0);
    EXPECT_FLOAT_EQ(normalize_radians(-kPi), -kPi);
    EXPECT_FLOAT_EQ(normalize_radians(kPi), -kPi);
    EXPECT_FLOAT_EQ(normalize_radians(3 * kPi), -kPi);
    EXPECT_NEAR(normalize_radians(90), 2.0354057f, 1e-5);  // 90 - 14 * 2pi
}

// Screen y points down: "up" is -y.
TEST(Rotation, TurnsTheVectorToTheTarget) {
    EXPECT_NEAR(rotation(0, 0, 0, -1, kPi / 2), 0, 1e-6);       // already up
    EXPECT_NEAR(rotation(0, 0, 1, 0, kPi / 2), kPi / 2, 1e-6);  // right -> up
    EXPECT_NEAR(rotation(0, 0, 0, 1, kPi / 2), -kPi, 1e-6);     // down -> up, wrapped
}

TEST(TransformRect, ShiftsAlongItsOwnYAndSquaresTheLongSide) {
    expect_rect(transform_rect({100, 50, 20, 10, 0}, 2, -0.5f), {100, 45, 40, 40, 0});
    // Rotated a quarter turn clockwise: its y axis is the screen's -x.
    expect_rect(transform_rect({100, 50, 10, 20, kPi / 2}, 2, -0.5f),
                {110, 50, 40, 40, kPi / 2});
}

// Values from python/signstream/hands/hands_onnx.py palm_roi on the same palm.
TEST(PalmRoi, MatchesPython) {
    Palm palm{{0, 0, 20, 10}, {}, 0.9f};
    palm.keypoints[0] = 10, palm.keypoints[1] = 10;  // wrist below
    palm.keypoints[4] = 10, palm.keypoints[5] = 0;   // middle finger MCP above
    expect_rect(palm_roi(palm), {12.240358f, 0.53001213f, 52, 52, 0.46460724f});
}

// An upright hand: wrist (100, 200), MCPs at y 120, PIPs at y 100. The
// fingertips and other joints are far off and must be ignored.
std::array<float, kLandmarks * 3> upright_hand(float dx = 0) {
    std::array<float, kLandmarks * 3> p;
    p.fill(1000);
    const std::pair<int, cv::Point2f> track[] = {
        {0, {100, 200}}, {1, {80, 190}},  {2, {70, 170}},   {3, {65, 150}},
        {5, {80, 120}},  {6, {80, 100}},  {9, {100, 120}},  {10, {100, 100}},
        {13, {120, 120}}, {14, {120, 100}}, {17, {135, 125}}, {18, {135, 105}}};
    for (const auto& [i, xy] : track) {
        p[3 * i] = xy.x + dx;
        p[3 * i + 1] = xy.y;
    }
    return p;
}

// Values from python/signstream/hands/hands_onnx.py landmarks_roi on the same hands.
// Palm ROIs from first on; another player's ROI before first. 100 px squares:
// 20 px apart overlap by IoU 0.67, 30 px by 0.54, 300 px not at all.
TEST(AddTracked, DropsATrackedRoiOverlappingANewPalmOnly) {
    const RotatedRect other{100, 100, 100, 100}, palm{400, 100, 100, 100};
    std::vector<RotatedRect> rois = {other, palm};
    const std::vector<RotatedRect> tracked = {{420, 100, 100, 100}, {130, 100, 100, 100}};
    add_tracked(rois, 1, tracked, 0.5f);
    ASSERT_EQ(rois.size(), 3u);
    EXPECT_EQ(rois[2].cx, 130);
}

TEST(LandmarksRoi, BoundsTheTrackPointsSquaredScaledAndShifted) {
    // Bounds x 65..135, y 100..200: center (100, 150), 70 x 100; side 2 x 100,
    // moved 0.1 x 100 up.
    expect_rect(landmarks_roi(upright_hand()), {100, 140, 200, 200, 0});
}

TEST(LandmarksRoi, FollowsTheHandsRotation) {
    // Turned a quarter clockwise about (100, 150): fingers point right.
    std::array<float, kLandmarks * 3> p = upright_hand();
    for (std::size_t i = 0; i < p.size(); i += 3) {
        const float dx = p[i] - 100, dy = p[i + 1] - 150;
        p[i] = 100 - dy;
        p[i + 1] = 150 + dx;
    }
    expect_rect(landmarks_roi(p), {110, 150, 200, 200, kPi / 2});
}

// All x < 0 (hand past the left edge): MediaPipe's max starts at FLT_MIN, so
// max x is ~0 and the rect is wider than the hand (235, not 200).
TEST(LandmarksRoi, KeepsMediaPipesFltMinStart) {
    expect_rect(landmarks_roi(upright_hand(-300)), {-176.25f, 140, 235, 235, 0});
}

// python/tests/golden: landmarks_roi of each hand in hands_out.
TEST(LandmarksRoi, MatchesPythonGolden) {
    const NpyArray hands = golden("hands_out.npy"), tracks = golden("tracks_out.npy");
    constexpr std::size_t kHandRow = kLandmarks * 3 + 2;  // points, presence, P(right)
    ASSERT_EQ(hands.shape.at(0), tracks.shape.at(0));
    for (std::size_t i = 0; i < hands.shape[0]; ++i) {
        std::array<float, kLandmarks * 3> p;
        std::copy_n(&hands.data.at(i * kHandRow), p.size(), p.begin());
        const float* e = &tracks.data.at(i * 5);
        const RotatedRect r = landmarks_roi(p);
        EXPECT_NEAR(r.cx, e[0], 1e-3) << i;
        EXPECT_NEAR(r.cy, e[1], 1e-3) << i;
        EXPECT_NEAR(r.w, e[2], 1e-3) << i;
        EXPECT_NEAR(r.h, e[3], 1e-3) << i;
        EXPECT_NEAR(r.rotation, e[4], 1e-6) << i;
    }
}

}  // namespace
}  // namespace signstream
