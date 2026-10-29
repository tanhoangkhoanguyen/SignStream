#include "signstream/vision/person_tracker.h"

#include <gtest/gtest.h>

#include <vector>

namespace signstream {
namespace {

constexpr double kFrame = 1.0 / 30;

// A person whose face is 40 px wide, centered on (x, y).
Person at(float x, float y = 100) { return {{x - 20, y - 20, x + 20, y + 20}, {}, 0.9f}; }

std::vector<int> ids(PersonTracker& tracker) {
    std::vector<int> out;
    for (const TrackedPerson& p : tracker.people()) {
        out.push_back(p.player ? p.id : -1 - p.id);  // players >= 0
    }
    return out;
}

// Swaying 19 px, under half a face width, from where it stopped.
TEST(PersonTracker, StandingStillHalfASecondMakesAPlayer) {
    PersonTracker tracker;
    for (int k = 0; k <= 15; ++k) {
        tracker.update(std::vector{at(100.0f + 19 * (k % 2))}, k / 30.0);
        ASSERT_EQ(ids(tracker), std::vector{k < 15 ? -1 : 0}) << "frame " << k;
    }
}

// Walking slowly, ~0.5 m/s: 4.5 px (0.11 face width) a frame at 30 fps.
TEST(PersonTracker, APasserByIsTrackedButNeverAPlayer) {
    PersonTracker tracker;
    for (int k = 0; k < 60; ++k) {
        tracker.update(std::vector{at(100.0f + 4.5f * k)}, k / 30.0);
        ASSERT_EQ(ids(tracker), std::vector{-1}) << "frame " << k;
    }
}

TEST(PersonTracker, MatchesTheNearestFaceWhateverTheDetectionOrder) {
    PersonTracker tracker;
    tracker.update(std::vector{at(100), at(300)}, 0);
    tracker.update(std::vector{at(310), at(90)}, kFrame);
    const auto people = tracker.people();
    ASSERT_EQ(people.size(), 2u);
    EXPECT_EQ(people[0].id, 0);
    EXPECT_EQ(people[0].pose.box[0], 70);
    EXPECT_EQ(people[1].pose.box[0], 290);
}

TEST(PersonTracker, DropsAMissedPersonUnlessAPlayerWithHands) {
    PersonTracker tracker;
    tracker.update(std::vector{at(100), at(300)}, 0);
    tracker.update(std::vector{at(100), at(300), at(500)}, 0.5);
    ASSERT_EQ(ids(tracker), (std::vector{0, 1, -3}));
    tracker.people()[0].hands = 1;
    tracker.update({}, 0.5 + kFrame);
    EXPECT_EQ(ids(tracker), std::vector{0});
}

// Person 0 stops last: it waits for a free place, though it is the oldest.
TEST(PersonTracker, AtMostThreePlayersFirstComeFirstServed) {
    PersonTracker tracker;
    const auto frame = [&](float x0, double t) {
        tracker.update(std::vector{at(x0), at(300), at(500), at(700)}, t);
    };
    frame(100, 0);
    frame(130, 0.3);  // moved 0.75 face width: still from 0.3
    frame(130, 0.5);
    ASSERT_EQ(ids(tracker), (std::vector{-1, 1, 2, 3}));
    frame(130, 0.8);
    ASSERT_EQ(ids(tracker), (std::vector{-1, 1, 2, 3}));
    tracker.update(std::vector{at(130), at(300), at(500)}, 0.9);  // 3 leaves
    EXPECT_EQ(ids(tracker), (std::vector{0, 1, 2}));
}

}  // namespace
}  // namespace signstream
