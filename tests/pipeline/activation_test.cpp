#include "signstream/pipeline/activation.h"

#include <gtest/gtest.h>

#include <initializer_list>
#include <optional>
#include <utility>
#include <vector>

namespace signstream {
namespace {

constexpr int A = 0, B = 1;

Probs probs(std::initializer_list<std::pair<std::size_t, float>> classes) {
    Probs p{};
    for (const auto& [c, v] : classes) {
        p[c] = v;
    }
    return p;
}

const Probs kIdleFrame = probs({{kIdle, 1.0f}}), kA = probs({{A, 1.0f}}), kB = probs({{B, 1.0f}});

// What fires on each frame, -1 for nothing.
std::vector<int> run(Activation& a, std::initializer_list<Probs> frames) {
    std::vector<int> out;
    for (const Probs& p : frames) {
        const auto label = a.step(p);
        out.push_back(label ? static_cast<int>(*label) : -1);
    }
    return out;
}

// Window 2, A by 0.2 then by 0.6: 0.2, 0.4, then 0.6 > tau 0.5 once the weak
// frame left the window (the mean of all three is 0.47). Held: nothing more.
TEST(Activation, FiresWhenTheWindowMarginBeatsTau) {
    Activation a(0.5f, 2);
    const Probs weak = probs({{A, 0.6f}, {B, 0.4f}}), strong = probs({{A, 0.8f}, {B, 0.2f}});
    EXPECT_EQ(run(a, {weak, strong, strong, strong, strong}), (std::vector<int>{-1, -1, A, -1, -1}));
}

// No idle needed between different signs.
TEST(Activation, AnotherSignFiresAtOnce) {
    Activation a(0.5f, 2);
    EXPECT_EQ(run(a, {kA, kA, kB, kB, kB, kA, kA}), (std::vector<int>{A, -1, -1, B, -1, -1, A}));
}

// Rearm 3: idle runs of 2 and 1 frames are not 3 in a row; after 3, A again.
TEST(Activation, TheSameSignAgainOnlyAfterIdleFrames) {
    Activation a(0.4f, 2, 3);
    EXPECT_EQ(run(a, {kA, kIdleFrame, kIdleFrame, kA, kA, kIdleFrame, kA, kA}),
              (std::vector<int>{A, -1, -1, -1, -1, -1, -1, -1}));
    EXPECT_EQ(run(a, {kIdleFrame, kIdleFrame, kIdleFrame, kA}), (std::vector<int>{-1, -1, -1, A}));
}

// Idle is not the second class: A 0.45 vs B 0.15 is a 0.3 margin, though idle has 0.4.
TEST(Activation, IdleIsNotInTheMargin) {
    Activation a(0.25f);
    EXPECT_EQ(run(a, {probs({{A, 0.45f}, {kIdle, 0.4f}, {B, 0.15f}})}), (std::vector<int>{A}));
}

}  // namespace
}  // namespace signstream
