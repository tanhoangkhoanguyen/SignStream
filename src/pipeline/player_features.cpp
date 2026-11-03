#include "signstream/pipeline/player_features.h"

#include <future>

#include "signstream/vision/slots.h"

namespace signstream {

// The pose detector on 2 threads, alongside the hand models (bench/realtime.md).
PlayerFeatures::PlayerFeatures(const std::filesystem::path& models_dir)
    : pose_(models_dir / "pose_detector.onnx", 2), hands_(models_dir) {}

std::span<const PlayerFrame> PlayerFeatures::run(const cv::Mat& bgr, double t, StageTimes* times) {
    // The pose detector runs alongside the hands of the players known up to the
    // last frame: neither needs the other (bench/realtime.md, ~20% less per frame).
    auto pose = std::async(std::launch::async, [&] { pose_.detect(bgr, people_); });
    hands_.track(bgr, tracker_.people(), times);
    pose.get();
    tracker_.update(people_, t);  // keeps players whose hands are tracked
    players_.clear();
    for (const TrackedPerson& p : tracker_.people()) {
        if (p.player) {
            PlayerFrame& f = players_.emplace_back();
            f.id = p.id;
            f.hands = p.hands;
            assign_slots(std::span(p.found).first(p.hands), f.raw);
            normalize(f.raw, f.features);
        }
    }
    return players_;
}

}  // namespace signstream
