#pragma once

#include <array>
#include <chrono>

namespace signstream {

// Wall time summed per pipeline stage, to find the bottleneck (#26).
class StageTimes {
public:
    enum Stage { kDecode, kPalm, kLandmark, kWrite, kStageCount };
    using Clock = std::chrono::steady_clock;

    // Adds now - start to stage s. Returns now: the next stage's start.
    Clock::time_point add(Stage s, Clock::time_point start) {
        const Clock::time_point now = Clock::now();
        seconds_[s] += std::chrono::duration<double>(now - start).count();
        return now;
    }
    double seconds(Stage s) const { return seconds_[s]; }

    void merge(const StageTimes& other) {
        for (int s = 0; s < kStageCount; ++s) {
            seconds_[s] += other.seconds_[s];
        }
    }

private:
    std::array<double, kStageCount> seconds_{};
};

}  // namespace signstream
