#include "signstream/vision/dedup.h"

#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>

#include "signstream/vision/palm_detector.h"

namespace signstream {
namespace {

using Points = std::array<float, kLandmarks * 3>;

float distance(const Points& a, int i, const Points& b, int j) {
    return std::hypot(a[3 * i] - b[3 * j], a[3 * i + 1] - b[3 * j + 1]);
}

float baseline(const Points& p) {
    constexpr int kWrist = 0, kIndexMcp = 5, kPinkyMcp = 17;
    return std::max({distance(p, kWrist, p, kIndexMcp), distance(p, kIndexMcp, p, kPinkyMcp),
                     distance(p, kPinkyMcp, p, kWrist)});
}

std::array<float, 4> bounds(const Points& p) {
    std::array<float, 4> b = {FLT_MAX, FLT_MAX, -FLT_MAX, -FLT_MAX};
    for (std::size_t i = 0; i < p.size(); i += 3) {
        b = {std::min(b[0], p[i]), std::min(b[1], p[i + 1]), std::max(b[2], p[i]),
             std::max(b[3], p[i + 1])};
    }
    return b;
}

}  // namespace

bool same_hand(const DetectedHand& a, const DetectedHand& b) {
    constexpr float kDistanceRatio = 0.2f;
    constexpr int kMinMatched = 10;  // of 21
    constexpr float kMinIou = 0.2f;
    const float threshold = kDistanceRatio * std::max(baseline(a.points), baseline(b.points));
    int matched = 0;
    for (int i = 0; i < static_cast<int>(kLandmarks); ++i) {
        matched += distance(a.points, i, b.points, i) < threshold;
    }
    return matched >= kMinMatched && iou(bounds(a.points), bounds(b.points)) > kMinIou;
}

void deduplicate(std::vector<DetectedHand>& hands) {
    std::size_t kept = 0;
    for (std::size_t i = 0; i < hands.size(); ++i) {
        const auto first = hands.begin(), last = first + static_cast<std::ptrdiff_t>(kept);
        if (std::none_of(first, last, [&](const DetectedHand& k) { return same_hand(hands[i], k); })) {
            hands[kept++] = hands[i];
        }
    }
    hands.resize(kept);
}

}  // namespace signstream
