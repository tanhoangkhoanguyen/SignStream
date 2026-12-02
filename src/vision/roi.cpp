#include "signstream/vision/roi.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <iterator>
#include <numbers>

namespace signstream {

float normalize_radians(float angle) {
    constexpr float kPi = std::numbers::pi_v<float>;
    return angle - 2 * kPi * std::floor((angle + kPi) / (2 * kPi));
}

float rotation(float start_x, float start_y, float end_x, float end_y, float target) {
    return normalize_radians(target - std::atan2(-(end_y - start_y), end_x - start_x));
}

std::array<float, 4> bounds_box(const RotatedRect& r) {
    return {r.cx - r.w / 2, r.cy - r.h / 2, r.cx + r.w / 2, r.cy + r.h / 2};
}

void add_tracked(std::vector<RotatedRect>& rois, std::size_t first,
                 std::span<const RotatedRect> tracked, float max_iou) {
    const auto begin = static_cast<std::ptrdiff_t>(first), end = std::ssize(rois);
    for (const RotatedRect& t : tracked) {
        const std::array<float, 4> box = bounds_box(t);
        if (std::none_of(rois.begin() + begin, rois.begin() + end,
                         [&](const RotatedRect& r) { return iou(bounds_box(r), box) > max_iou; })) {
            rois.push_back(t);
        }
    }
}

RotatedRect transform_rect(const RotatedRect& rect, float scale, float shift_y) {
    const float c = std::cos(rect.rotation), s = std::sin(rect.rotation);
    const float side = std::max(rect.w, rect.h) * scale;
    return {rect.cx - rect.h * shift_y * s, rect.cy + rect.h * shift_y * c, side, side,
            rect.rotation};
}

RotatedRect palm_roi(const Palm& palm) {
    // DetectionsToRects + RectTransformation options from hand_detector_graph.cc.
    // The target angle is set in a radians field as 90: 90 rad, ~116.6 deg after
    // normalizing. Kept as MediaPipe runs it (docs/MODELS.md, Pipeline check).
    constexpr float kTargetAngle = 90;
    constexpr float kScale = 2.6f;
    constexpr float kShiftY = -0.5f;
    const auto& [xmin, ymin, xmax, ymax] = palm.box;
    const auto& k = palm.keypoints;  // 0 = wrist center, 2 = middle finger MCP
    const RotatedRect rect = {(xmin + xmax) / 2, (ymin + ymax) / 2, xmax - xmin, ymax - ymin,
                              rotation(k[0], k[1], k[4], k[5], kTargetAngle)};
    return transform_rect(rect, kScale, kShiftY);
}

namespace {

constexpr int kTrack[] = {0, 1, 2, 3, 5, 6, 9, 10, 13, 14, 17, 18};  // wrist, finger bases

}  // namespace

RotatedRect landmarks_roi(const std::array<float, kLandmarks * 3>& points) {
    // HandLandmarksToRect + RectTransformation options from hand_landmarks_detector_graph.cc.
    constexpr float kScale = 2.0f;
    constexpr float kShiftY = -0.1f;
    const auto x = [&](int i) { return points[3 * kTrack[i]]; };
    const auto y = [&](int i) { return points[3 * kTrack[i] + 1]; };
    // Wrist -> middle of the middle MCP and (index MCP + ring MCP) / 2, to point up.
    const float angle = rotation(x(0), y(0), ((x(4) + x(8)) / 2 + x(6)) / 2,
                                 ((y(4) + y(8)) / 2 + y(6)) / 2, std::numbers::pi_v<float> / 2);
    // xmin, ymin, xmax, ymax of the track points mapped by f. MediaPipe starts
    // each max at FLT_MIN (smallest positive float), not -inf.
    const auto bounds = [&](auto&& f) {
        std::array<float, 4> b = {FLT_MAX, FLT_MAX, FLT_MIN, FLT_MIN};
        for (int i = 0; i < std::ssize(kTrack); ++i) {
            const cv::Point2f p = f(x(i), y(i));
            b = {std::min(b[0], p.x), std::min(b[1], p.y), std::max(b[2], p.x), std::max(b[3], p.y)};
        }
        return b;
    };
    const auto a = bounds([](float px, float py) { return cv::Point2f(px, py); });
    const float cx = (a[0] + a[2]) / 2, cy = (a[1] + a[3]) / 2;
    // The same points in the rect's own frame: turned by -angle about (cx, cy).
    const float c = std::cos(-angle), s = std::sin(-angle);
    const auto r = bounds([&](float px, float py) {
        return cv::Point2f((px - cx) * c - (py - cy) * s, (px - cx) * s + (py - cy) * c);
    });
    const float mx = (r[0] + r[2]) / 2, my = (r[1] + r[3]) / 2;  // turned back by +angle
    const RotatedRect rect = {cx + mx * c + my * s, cy - mx * s + my * c, r[2] - r[0], r[3] - r[1],
                              angle};
    return transform_rect(rect, kScale, kShiftY);
}

}  // namespace signstream
