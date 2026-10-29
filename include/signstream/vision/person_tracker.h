#pragma once

#include <cstddef>
#include <span>
#include <vector>

#include "signstream/vision/pose_detector.h"

namespace signstream {

inline constexpr std::size_t kMaxPlayers = 3;

struct TrackedPerson {
    int id;
    Person pose;             // last detection, frame pixels
    float still_x, still_y;  // face center where it last stopped
    double still_since;      // s, when it stopped there
    double seen;             // s, last detection
    bool player = false;     // stood still long enough to sign
    std::size_t hands = 0;   // hands tracked last frame, set by the hand stage
};

// People across frames (#67), matched to the pose detector's by nearest face
// center. A person becomes a player after standing still 0.5 s, so passers-by
// never start the pipeline; at most kMaxPlayers, first come first served. A
// person the detector misses is dropped, unless a player with tracked hands.
class PersonTracker {
public:
    // This frame's detections (PoseDetector::detect) at time t, in seconds.
    void update(std::span<const Person> detections, double t);

    // Oldest first.
    std::span<TrackedPerson> people() { return people_; }

private:
    std::vector<TrackedPerson> people_;
    std::vector<char> used_;  // per detection, reused
    int next_id_ = 0;
};

}  // namespace signstream
