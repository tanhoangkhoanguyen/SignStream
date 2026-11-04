#pragma once

#include <array>
#include <cstddef>
#include <filesystem>
#include <span>
#include <vector>

#include <opencv2/core/mat.hpp>

#include "signstream/frame.h"
#include "signstream/pipeline/normalize.h"
#include "signstream/stage_times.h"
#include "signstream/vision/person_tracker.h"
#include "signstream/vision/player_hands.h"
#include "signstream/vision/pose_detector.h"

namespace signstream {

// One player's frame: FrameFeatures's output for that player alone.
struct PlayerFrame {
    int id;                                 // same player across frames (TrackedPerson)
    std::size_t hands;                      // hands found: none means idle
    std::array<float, kFrameFloats> raw;    // hands in slots, frame pixels
    std::array<float, kFeatures> features;  // classifier input
};

// Live frames -> each player's classifier input (#67): people found by the
// pose detector, players kept across frames (PersonTracker), their hands
// (PlayerHands), each put in slots and normalized as the ETL. The pose
// detector runs on its own thread alongside the hands, so a new player's hands
// come from the next frame on.
class PlayerFeatures {
public:
    // Throws as PoseDetector and PlayerHands.
    explicit PlayerFeatures(const std::filesystem::path& models_dir);

    // Next BGR frame, captured at t seconds: the players, oldest first. If
    // times is given, adds the palm and landmark stages' time to it.
    std::span<const PlayerFrame> run(const cv::Mat& bgr, double t, StageTimes* times = nullptr);

private:
    PoseDetector pose_;
    PersonTracker tracker_;
    PlayerHands hands_;
    std::vector<Person> people_;        // per-frame buffers, reused
    std::vector<PlayerFrame> players_;
};

}  // namespace signstream
