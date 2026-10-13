#include "core/normalize.h"

#include <gtest/gtest.h>

#include <array>
#include <fstream>
#include <span>

#include "core/npy.h"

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

// The hand part of python/tests/golden/normalize_out.npy (first 2 x 84 floats).
TEST(Normalize, HandsMatchPythonGolden) {
    const auto load = [](const char* name) {
        std::ifstream in(std::string(SIGNSTREAM_SOURCE_DIR "/python/tests/golden/") + name,
                         std::ios::binary);
        return read_npy(in);
    };
    const NpyArray in = load("normalize_in.npy"), expected = load("normalize_out.npy");
    const std::size_t features = expected.shape[1];
    for (std::size_t t = 0; t < in.shape[0]; ++t) {
        for (std::size_t slot = 0; slot < 2; ++slot) {
            const std::span<const float, kHandFloats> hand(
                in.data.data() + t * kFrameFloats + slot * kHandFloats, kHandFloats);
            Hand out;
            normalize_hand(hand, hand_box(hand), out);
            for (std::size_t i = 0; i < kHandFloats; ++i) {
                EXPECT_NEAR(out[i], expected.data[t * features + slot * kHandFloats + i], 1e-5)
                    << "frame " << t << " slot " << slot << " float " << i;
            }
        }
    }
}

}  // namespace
}  // namespace signstream
