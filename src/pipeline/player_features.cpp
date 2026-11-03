#include "signstream/pipeline/player_features.h"

#include "signstream/vision/slots.h"

namespace signstream {

PlayerFeatures::PlayerFeatures(const std::filesystem::path& models_dir)
    : pose_(models_dir / "pose_detector.onnx"), hands_(models_dir) {}

std::span<const PlayerFrame> PlayerFeatures::run(const cv::Mat& bgr, double t, StageTimes* times) {
    pose_.detect(bgr, people_);
    tracker_.update(people_, t);  // keeps players by last frame's hands
    hands_.track(bgr, tracker_.people(), times);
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
