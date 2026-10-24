#include "signstream/vision/slots.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <stdexcept>
#include <vector>

#include "golden.h"

namespace signstream {
namespace {

using Frame = std::array<float, kFrameFloats>;

// Wrist at wrist_x, the other 20 points around rest_x; seed varies y and z.
DetectedHand hand(float wrist_x, bool right, float rest_x = -1, int seed = 0) {
    DetectedHand h{{}, right};
    for (std::size_t i = 0; i < kLandmarks; ++i) {
        h.points[i * 3] = (i == 0 || rest_x < 0 ? wrist_x : rest_x) + static_cast<float>(i);
        h.points[i * 3 + 1] = static_cast<float>(100 + seed * 50 + i);
        h.points[i * 3 + 2] = static_cast<float>(seed) - static_cast<float>(i) / 4;
    }
    return h;
}

Frame assign(const std::vector<DetectedHand>& hands) {
    Frame frame;
    frame.fill(7);  // stale data from a previous frame must not survive
    assign_slots(hands, frame);
    return frame;
}

// Slot s of frame holds hand (presence 1), or all zeros if hand is null.
void expect_slot(const Frame& frame, std::size_t s, const DetectedHand* hand) {
    for (std::size_t i = 0; i < kLandmarks; ++i) {
        const float* p = frame.data() + s * kHandFloats + i * kChannels;
        for (std::size_t c = 0; c < 3; ++c) {
            EXPECT_EQ(p[c], hand ? hand->points[i * 3 + c] : 0) << "slot " << s << " point " << i;
        }
        EXPECT_EQ(p[3], hand ? 1 : 0) << "slot " << s << " point " << i;
    }
}

TEST(Slots, NoHandsIsAllZeros) {
    EXPECT_EQ(assign({}), Frame{});
}

TEST(Slots, TwoHandsByWristXWhateverTheLabels) {
    for (const bool label : {true, false}) {
        const DetectedHand left_of_image = hand(100, label, -1, 1), other = hand(400, label, -1, 2);
        for (const auto& order : {std::vector{left_of_image, other}, std::vector{other, left_of_image}}) {
            const Frame frame = assign(order);
            expect_slot(frame, 0, &left_of_image);
            expect_slot(frame, 1, &other);
        }
    }
}

TEST(Slots, TwoHandsUseWristNotHandCenter) {
    // Crossed: wrist further left, fingers further right than the other hand.
    const DetectedHand a = hand(100, false, 500, 1), b = hand(200, true, 150, 2);
    const Frame frame = assign({b, a});
    expect_slot(frame, 0, &a);
    expect_slot(frame, 1, &b);
}

TEST(Slots, TwoHandsTieKeepsDetectionOrder) {
    const DetectedHand a = hand(100, false, -1, 1), b = hand(100, true, -1, 2);
    const Frame frame = assign({a, b});
    expect_slot(frame, 0, &a);
    expect_slot(frame, 1, &b);
}

TEST(Slots, OneHandByHandedness) {
    const DetectedHand right = hand(300, true), left = hand(300, false);
    Frame frame = assign({right});
    expect_slot(frame, 0, &right);
    expect_slot(frame, 1, nullptr);
    frame = assign({left});
    expect_slot(frame, 0, nullptr);
    expect_slot(frame, 1, &left);
}

TEST(Slots, MoreThanTwoHandsThrows) {
    Frame frame;
    const std::vector<DetectedHand> hands = {hand(1, true), hand(2, true), hand(3, true)};
    EXPECT_THROW(assign_slots(hands, frame), std::invalid_argument);
}

// python/tests/golden: extract.assign_slots on every frame of the tracking
// takes (0, 1 left, 1 right and 2 hands), from the same hands.
TEST(Slots, MatchesPythonGolden) {
    const NpyArray hands = golden("track_out.npy"), frames = golden("track_frames.npy");
    const NpyArray expected = golden("track_slots.npy");
    constexpr std::size_t kRow = kLandmarks * 3 + 1;  // points, right
    std::vector<DetectedHand> detected;
    std::size_t row = 0;
    for (std::size_t f = 0; f < frames.shape.at(0); ++f) {
        detected.clear();
        for (int i = 0; i < frames.data[2 * f]; ++i, ++row) {
            DetectedHand& h = detected.emplace_back();
            std::copy_n(&hands.data.at(row * kRow), h.points.size(), h.points.begin());
            h.right = hands.data[row * kRow + kRow - 1] == 1;
        }
        const Frame frame = assign(detected);
        EXPECT_TRUE(std::equal(frame.begin(), frame.end(), &expected.data.at(f * kFrameFloats)))
            << "frame " << f;
    }
    EXPECT_EQ(row, hands.shape.at(0));
}

}  // namespace
}  // namespace signstream
