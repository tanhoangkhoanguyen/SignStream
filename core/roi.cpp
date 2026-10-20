#include "core/roi.h"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace signstream {

float normalize_radians(float angle) {
    constexpr float kPi = std::numbers::pi_v<float>;
    return angle - 2 * kPi * std::floor((angle + kPi) / (2 * kPi));
}

float rotation(float start_x, float start_y, float end_x, float end_y, float target) {
    return normalize_radians(target - std::atan2(-(end_y - start_y), end_x - start_x));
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

}  // namespace signstream
