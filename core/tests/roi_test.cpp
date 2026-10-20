#include "core/roi.h"

#include <gtest/gtest.h>

#include <numbers>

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

// Values from python/hands_onnx.py palm_roi on the same palm.
TEST(PalmRoi, MatchesPython) {
    Palm palm{{0, 0, 20, 10}, {}, 0.9f};
    palm.keypoints[0] = 10, palm.keypoints[1] = 10;  // wrist below
    palm.keypoints[4] = 10, palm.keypoints[5] = 0;   // middle finger MCP above
    expect_rect(palm_roi(palm), {12.240358f, 0.53001213f, 52, 52, 0.46460724f});
}

}  // namespace
}  // namespace signstream
