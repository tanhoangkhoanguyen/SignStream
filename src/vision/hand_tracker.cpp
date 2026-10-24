#include "signstream/vision/hand_tracker.h"

#include <algorithm>
#include <array>

#include "signstream/vision/dedup.h"
#include "signstream/vision/roi.h"

namespace signstream {
namespace {

// xmin, ymin, xmax, ymax of the rect, rotation ignored (rectangle_util.cc ToRectangle).
std::array<float, 4> bounds_box(const RotatedRect& r) {
    return {r.cx - r.w / 2, r.cy - r.h / 2, r.cx + r.w / 2, r.cy + r.h / 2};
}

}  // namespace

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
        // HandAssociation: tracked ROIs first; a palm joins unless it overlaps one kept.
        for (const Palm& palm : palms_) {
            const RotatedRect roi = palm_roi(palm);
            if (std::none_of(rois_.begin(), rois_.end(), [&](const RotatedRect& r) {
                    return iou(bounds_box(r), bounds_box(roi)) > kMinTracking;
                })) {
                rois_.push_back(roi);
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
