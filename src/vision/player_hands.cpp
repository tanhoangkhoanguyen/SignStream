#include "signstream/vision/player_hands.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <span>

#include "signstream/vision/dedup.h"
#include "signstream/vision/roi.h"

namespace signstream {

PlayerHands::PlayerHands(const std::filesystem::path& models_dir, int threads)
    : palms_(models_dir, threads),
      landmarker_(models_dir / "hand_landmarks_detector.onnx", threads, kMaxPlayers * kNumHands) {}

void PlayerHands::track(const cv::Mat& bgr, std::span<TrackedPerson> people, StageTimes* times) {
    auto start = times ? StageTimes::Clock::now() : StageTimes::Clock::time_point{};
    rois_.clear();
    owners_.clear();
    poses_.clear();
    searched_.clear();
    for (std::size_t i = 0; i < people.size(); ++i) {
        const TrackedPerson& p = people[i];
        if (!p.player) {
            continue;
        }
        if (p.hands < kNumHands) {  // ROIs after the palm search
            poses_.push_back(p.pose);
            searched_.push_back(i);
            continue;
        }
        for (const DetectedHand& hand : p.found) {
            rois_.push_back(landmarks_roi(hand.points));
            owners_.push_back(i);
        }
    }
    if (!poses_.empty()) {
        ++palm_runs_;
        palms_.detect(bgr, poses_, found_);
        // Per player: palms first, then tracked ROIs (as HandTracker), up to
        // kNumHands (which keeps found in bounds).
        std::array<RotatedRect, kNumHands> tracked;
        for (std::size_t j = 0; j < searched_.size(); ++j) {
            const TrackedPerson& p = people[searched_[j]];
            const std::size_t first = rois_.size();
            for (const PersonPalm& palm : found_) {
                if (palm.person == j) {
                    rois_.push_back(palm_roi(palm.palm));
                }
            }
            for (std::size_t h = 0; h < p.hands; ++h) {
                tracked[h] = landmarks_roi(p.found[h].points);
            }
            add_tracked(rois_, first, std::span(tracked).first(p.hands), kMinTracking);
            rois_.resize(std::min(rois_.size(), first + kNumHands));
            owners_.resize(rois_.size(), searched_[j]);
        }
        if (times) {
            start = times->add(StageTimes::kPalm, start);
        }
    }
    for (TrackedPerson& p : people) {
        p.hands = 0;
    }
    if (rois_.empty()) {
        return;
    }
    landmarker_.run(bgr, rois_);
    for (std::size_t k = 0; k < rois_.size(); ++k) {
        TrackedPerson& p = people[owners_[k]];
        DetectedHand& hand = p.found[p.hands];  // the ROIs are made: safe to overwrite
        const auto kept = p.found.begin() + static_cast<std::ptrdiff_t>(p.hands);
        const auto same = [&](const DetectedHand& h) { return same_hand(h, hand); };
        if (landmarker_.hand(k, rois_[k], hand) > kMinPresence &&
            std::none_of(p.found.begin(), kept, same)) {
            ++p.hands;
        }
    }
    if (times) {
        times->add(StageTimes::kLandmark, start);
    }
}

}  // namespace signstream
