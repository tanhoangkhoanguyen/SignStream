#include "signstream/vision/hand_tracker.h"

#include <algorithm>

#include "signstream/vision/dedup.h"
#include "signstream/vision/roi.h"

namespace signstream {

HandTracker::HandTracker(const std::filesystem::path& models_dir, int threads)
    : detector_(models_dir / "hand_detector.onnx", threads),
      landmarker_(models_dir / "hand_landmarks_detector.onnx", threads),
      anchors_(ssd_anchors()) {}

void HandTracker::track(const cv::Mat& bgr, std::vector<DetectedHand>& out, StageTimes* times) {
    auto start = times ? StageTimes::Clock::now() : StageTimes::Clock::time_point{};
    rois_ = tracked_;
    if (rois_.size() < kNumHands) {
        ++detector_runs_;
        decode_palms(detector_.raw_boxes(), detector_.raw_scores(), anchors_, detector_.run(bgr),
                     kMinDetection, palms_);
        weighted_nms(palms_, kNumHands);
        // Palms first; a tracked ROI joins unless it overlaps one (docs/FORMAT.md).
        rois_.clear();
        for (const Palm& palm : palms_) {
            rois_.push_back(palm_roi(palm));
        }
        const std::size_t n = rois_.size();
        for (const RotatedRect& t : tracked_) {
            if (std::none_of(rois_.begin(), rois_.begin() + n, [&](const RotatedRect& r) {
                    return iou(bounds_box(r), bounds_box(t)) > kMinTracking;
                })) {
                rois_.push_back(t);
            }
        }
        rois_.resize(std::min(rois_.size(), kNumHands));
        if (times) {
            start = times->add(StageTimes::kPalm, start);
        }
    }
    out.clear();
    for (const RotatedRect& roi : rois_) {
        if (landmarker_.run(bgr, roi, out.emplace_back()) <= kMinPresence) {
            out.pop_back();
        }
    }
    deduplicate(out);
    tracked_.clear();
    for (const DetectedHand& hand : out) {
        tracked_.push_back(landmarks_roi(hand.points));
    }
    if (times) {
        times->add(StageTimes::kLandmark, start);
    }
}

}  // namespace signstream
