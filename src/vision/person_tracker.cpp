#include "signstream/vision/person_tracker.h"

#include <algorithm>
#include <cmath>

namespace signstream {

namespace {

float center_x(const Person& p) { return (p.box[0] + p.box[2]) / 2; }
float center_y(const Person& p) { return (p.box[1] + p.box[3]) / 2; }
float face_width(const Person& p) { return p.box[2] - p.box[0]; }

}  // namespace

void PersonTracker::update(std::span<const Person> detections, double t) {
    // Distances in face widths: about 0.3 per frame walking at 30 fps.
    constexpr float kMatch = 1;         // max face center move between frames
    constexpr float kStill = 0.5f;      // max face center drift while still
    constexpr double kStillTime = 0.5;  // s
    used_.assign(detections.size(), 0);
    for (TrackedPerson& p : people_) {  // oldest pick first
        float best = kMatch * face_width(p.pose);
        std::size_t match = detections.size();
        for (std::size_t i = 0; i < detections.size(); ++i) {
            const float d = std::hypot(center_x(detections[i]) - center_x(p.pose),
                                       center_y(detections[i]) - center_y(p.pose));
            if (!used_[i] && d < best) {
                best = d;
                match = i;
            }
        }
        if (match == detections.size()) {
            continue;
        }
        used_[match] = 1;
        p.pose = detections[match];
        p.seen = t;
        const float x = center_x(p.pose), y = center_y(p.pose);
        if (std::hypot(x - p.still_x, y - p.still_y) > kStill * face_width(p.pose)) {
            p.still_x = x;
            p.still_y = y;
            p.still_since = t;
        }
    }
    std::erase_if(people_, [t](const TrackedPerson& p) {
        return p.seen != t && !(p.player && p.hands > 0);
    });
    for (std::size_t i = 0; i < detections.size(); ++i) {
        if (!used_[i]) {
            const Person& d = detections[i];
            people_.push_back({next_id_++, d, center_x(d), center_y(d), t, t});
        }
    }
    auto players = static_cast<std::size_t>(std::ranges::count(people_, true, &TrackedPerson::player));
    for (TrackedPerson& p : people_) {
        if (!p.player && players < kMaxPlayers 
                      && t - p.still_since >= kStillTime) {
            p.player = true;
            ++players;
        }
    }
}

}  // namespace signstream
