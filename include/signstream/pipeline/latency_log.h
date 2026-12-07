#pragma once

#include <array>
#include <chrono>
#include <filesystem>
#include <vector>

namespace signstream {

// Per-frame timestamps of the realtime loop (#36), kept in memory and written
// once at the end, so measuring adds no I/O per frame.
class LatencyLog {
public:
    using Clock = std::chrono::steady_clock;
    // Frame captured, hand features, classified (classifier, activation,
    // combos), window drawn.
    enum Stamp { kCaptured, kFeatures, kClassified, kDisplayed, kStampCount };
    static constexpr std::array<const char*, kStampCount> kNames{"captured", "features", "classified",
                                                                "displayed"};
    using Frame = std::array<Clock::time_point, kStampCount>;

    void add(const Frame& frame) { frames_.push_back(frame); }

    // CSV: frame, then each stamp in ms since the first frame's capture.
    // Creates the parent folder. Throws std::runtime_error if it cannot write.
    void write(const std::filesystem::path& csv) const;

private:
    std::vector<Frame> frames_;
};

}  // namespace signstream
