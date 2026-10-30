#include "signstream/vision/person_palms.h"

#include <cmath>

#include "signstream/vision/hand_tracker.h"
#include "signstream/vision/person_tracker.h"

namespace signstream {

RotatedRect hand_crop(const Person& person) {
    constexpr float kDown = 0.3f;  // of the way from shoulders to hips
    constexpr float kSide = 1.6f;  // x upper-body radius
    const auto& k = person.keypoints;  // hip 0-1, shoulders 4-5, upper-body radius point 6-7
    const float side = kSide * std::hypot(k[6] - k[4], k[7] - k[5]);
    return {k[4] + kDown * (k[0] - k[4]), k[5] + kDown * (k[1] - k[5]), side, side};
}

PersonPalmDetector::PersonPalmDetector(const std::filesystem::path& models_dir, int threads)
    : detector_(models_dir / "hand_detector.onnx", threads, kMaxPlayers), anchors_(ssd_anchors()) {}

void PersonPalmDetector::detect(const cv::Mat& bgr, std::span<const Person> people,
                                std::vector<PersonPalm>& out) {
    out.clear();
    if (people.empty()) {
        return;
    }
    crops_.clear();
    for (const Person& p : people) {
        crops_.push_back(hand_crop(p));
    }
    detector_.run(bgr, crops_);
    for (std::size_t k = 0; k < people.size(); ++k) {
        decode_palms(detector_.raw_boxes(k), detector_.raw_scores(k), anchors_, crops_[k],
                     kMinDetection, palms_);
        weighted_nms(palms_, kNumHands);
        for (const Palm& palm : palms_) {
            out.push_back({k, palm});
        }
    }
}

}  // namespace signstream
