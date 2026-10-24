#include "signstream/pipeline/normalize.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <fstream>
#include <span>
#include <vector>

#include "signstream/io/npy.h"

namespace signstream {
namespace {

using Hand = std::array<float, kHandFloats>;

// 21 points spanning exactly [x0, x0 + w] x [y0, y0 + h], z varying, presence 1.
Hand hand(float x0, float y0, float w, float h) {
    Hand out{};
    for (std::size_t i = 0; i < kLandmarks; ++i) {
        const float t = static_cast<float>(i) / (kLandmarks - 1);
        out[i * kChannels] = x0 + w * t;
        out[i * kChannels + 1] = y0 + h * (1 - t * t);
        out[i * kChannels + 2] = 10 * t - 5;
        out[i * kChannels + 3] = 1;
    }
    return out;
}

Hand normalized(const Hand& h) {
    Hand out;
    normalize_hand(h, hand_box(h), out);
    return out;
}

TEST(Normalize, BoxIsSquareCenteredWithMargin) {
    const HandBox wide = hand_box(hand(100, 50, 40, 10));  // side 1.2 x 40
    EXPECT_TRUE(wide.valid);
    EXPECT_FLOAT_EQ(wide.side, 48);
    EXPECT_FLOAT_EQ(wide.x0, 96);
    EXPECT_FLOAT_EQ(wide.y0, 31);
    const HandBox tall = hand_box(hand(100, 50, 10, 40));
    EXPECT_FLOAT_EQ(tall.side, 48);
    EXPECT_FLOAT_EQ(tall.x0, 81);
    EXPECT_FLOAT_EQ(tall.y0, 46);
}

TEST(Normalize, HandLiesInUnitBoxPresenceOne) {
    const Hand out = normalized(hand(100, 50, 40, 10));
    EXPECT_FLOAT_EQ(out[0], 4.0f / 48);                       // x = 100 in a box from 96
    EXPECT_FLOAT_EQ(out[(kLandmarks - 1) * kChannels], 44.0f / 48);
    EXPECT_FLOAT_EQ(out[2], -5.0f / 48);                      // z / side
    for (std::size_t i = 3; i < kHandFloats; i += kChannels) {
        EXPECT_EQ(out[i], 1);
    }
}

TEST(Normalize, InvariantToPositionAndScale) {
    const Hand ref = normalized(hand(100, 50, 40, 30));
    Hand moved = hand(100, 50, 40, 30);
    for (std::size_t i = 0; i < kHandFloats; i += kChannels) {
        moved[i] = moved[i] * 2.5f + 300;  // farther right, closer to the camera
        moved[i + 1] = moved[i + 1] * 2.5f - 70;
        moved[i + 2] *= 2.5f;
    }
    const Hand out = normalized(moved);
    for (std::size_t i = 0; i < kHandFloats; ++i) {
        EXPECT_NEAR(out[i], ref[i], 1e-6) << i;
    }
}

TEST(Normalize, MissingOrTinyHandIsAllZeros) {
    Hand missing = hand(100, 50, 40, 30);
    for (std::size_t i = 3; i < kHandFloats; i += kChannels) {
        missing[i] = 0;
    }
    const Hand tiny = hand(100, 50, 0.5f, 0.5f);  // box side 0.6 px
    for (const Hand& h : {missing, tiny}) {
        EXPECT_FALSE(hand_box(h).valid);
        EXPECT_EQ(normalized(h), Hand{});
    }
}

using Features = std::array<float, kFeatures>;

Features normalized(const Hand& h0, const Hand& h1) {
    std::array<float, kFrameFloats> frame;
    std::ranges::copy(h0, frame.begin());
    std::ranges::copy(h1, frame.begin() + kHandFloats);
    Features out;
    normalize(frame, out);
    return out;
}

TEST(Normalize, LayoutIsHand0Hand1ThenWristVector) {
    const Hand h0 = hand(100, 50, 40, 30), h1 = hand(300, 80, 20, 35);
    const Features out = normalized(h0, h1);
    const Hand n0 = normalized(h0), n1 = normalized(h1);
    EXPECT_TRUE(std::equal(n0.begin(), n0.end(), out.begin()));
    EXPECT_TRUE(std::equal(n1.begin(), n1.end(), out.begin() + kHandFloats));
}

TEST(Normalize, WristVectorOverMeanBoxSide) {
    // Box sides 48 and 24 (mean 36); wrist 1 is 72 px left, 18 px below wrist 0.
    const Features out = normalized(hand(100, 50, 40, 10), hand(28, 68, 20, 10));
    EXPECT_FLOAT_EQ(out[kFrameFloats], -2.0f);
    EXPECT_FLOAT_EQ(out[kFrameFloats + 1], 0.5f);
}

TEST(Normalize, WristVectorIsZeroUnlessBothHandsValid) {
    const Hand tiny = hand(28, 68, 0.5f, 0.5f);
    for (const Features& out : {normalized(hand(100, 50, 40, 10), Hand{}),
                                normalized(Hand{}, hand(28, 68, 20, 10)),
                                normalized(hand(100, 50, 40, 10), tiny)}) {
        EXPECT_EQ(out[kFrameFloats], 0);
        EXPECT_EQ(out[kFrameFloats + 1], 0);
    }
}

// FORMAT.md parity: every frame of python/tests/golden (crossed, one hand,
// none, tiny box, out of frame, random) within 1e-5.
TEST(Normalize, MatchesPythonGolden) {
    const auto load = [](const char* name) {
        std::ifstream in(std::string(SIGNSTREAM_SOURCE_DIR "/python/tests/golden/") + name,
                         std::ios::binary);
        return read_npy(in);
    };
    const NpyArray in = load("normalize_in.npy"), expected = load("normalize_out.npy");
    ASSERT_EQ(expected.shape, (std::vector<std::size_t>{in.shape[0], kFeatures}));
    for (std::size_t t = 0; t < in.shape[0]; ++t) {
        Features out;
        normalize(std::span<const float, kFrameFloats>(in.data.data() + t * kFrameFloats,
                                                       kFrameFloats),
                  out);
        for (std::size_t i = 0; i < kFeatures; ++i) {
            EXPECT_NEAR(out[i], expected.data[t * kFeatures + i], 1e-5)
                << "frame " << t << " feature " << i;
        }
    }
}

}  // namespace
}  // namespace signstream
