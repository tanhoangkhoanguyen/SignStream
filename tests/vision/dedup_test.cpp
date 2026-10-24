#include "signstream/vision/dedup.h"

#include <gtest/gtest.h>

#include <initializer_list>
#include <vector>

namespace signstream {
namespace {

// Wrist (0, 100), index MCP (0, 0), pinky MCP (100, 0) and landmark 20 at
// (100, 100) span the bounds; baseline 141 (wrist - pinky MCP), so landmarks
// match within 28.3 px. The other 17 sit at (40, 40).
DetectedHand hand(float dx = 0) {
    DetectedHand h{};
    for (std::size_t i = 0; i < kLandmarks; ++i) {
        h.points[3 * i] = 40 + dx;
        h.points[3 * i + 1] = 40;
    }
    const auto set = [&](int i, float x, float y) {
        h.points[3 * i] = x + dx;
        h.points[3 * i + 1] = y;
    };
    set(0, 0, 100);
    set(5, 0, 0);
    set(17, 100, 0);
    set(20, 100, 100);
    return h;
}

constexpr int kInner[] = {1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 19};

// hand() with its first n inner landmarks moved right by d.
DetectedHand moved(int n, float d) {
    DetectedHand h = hand();
    for (int k = 0; k < n; ++k) {
        h.points[3 * kInner[k]] += d;
    }
    return h;
}

TEST(SameHand, NeedsTenLandmarksWithinAFifthOfTheBaseline) {
    EXPECT_TRUE(same_hand(hand(), hand()));
    EXPECT_TRUE(same_hand(hand(), moved(11, 35)));   // 10 matched
    EXPECT_FALSE(same_hand(hand(), moved(12, 35)));  // 9 matched
    // 25 px is within 0.2 x the longest baseline side (141), not the shortest (100).
    EXPECT_TRUE(same_hand(hand(), moved(12, 25)));
}

TEST(SameHand, UsesTheLargerHandsBaseline) {
    DetectedHand b = moved(12, 35);
    b.points[3 * 17 + 1] = -100;  // b's baseline 224: 35 px now matches
    EXPECT_TRUE(same_hand(hand(), b));
    EXPECT_TRUE(same_hand(b, hand()));
}

TEST(SameHand, NeedsOverlappingBounds) {
    // 10 landmarks equal; the other 11 (with landmark 20) out at (v, v).
    const auto spread = [](float v) {
        DetectedHand h = hand();
        for (int i : {20, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11}) {
            h.points[3 * i] = v;
            h.points[3 * i + 1] = v;
        }
        return h;
    };
    EXPECT_TRUE(same_hand(hand(), spread(150)));    // bounds IoU 0.44
    EXPECT_FALSE(same_hand(hand(), spread(1000)));  // bounds IoU 0.01
}

// Hands 20 px apart are one hand, 40 px apart are not. The 40 hand matches
// only the dropped 20 one: kept, as MediaPipe compares with kept hands only.
TEST(Deduplicate, KeepsTheFirstOfEachHandInOrder) {
    std::vector<DetectedHand> hands = {hand(), hand(20), hand(40), hand(500), hand(505)};
    deduplicate(hands);
    std::vector<float> wrist_x;
    for (const DetectedHand& h : hands) {
        wrist_x.push_back(h.points[0]);
    }
    EXPECT_EQ(wrist_x, (std::vector<float>{0, 40, 500}));
    hands.clear();
    deduplicate(hands);
    EXPECT_TRUE(hands.empty());
}

}  // namespace
}  // namespace signstream
