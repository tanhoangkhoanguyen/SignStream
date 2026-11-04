#pragma once

#include <cstddef>
#include <filesystem>
#include <span>
#include <vector>

#include "signstream/pipeline/player_features.h"

namespace signstream {

// Players joining and leaving across frames (#67), kept in memory and written
// once at the end, as LatencyLog. Ids are never reused, so on a take with a
// known number of people, every id beyond that number is an ID switch.
class PlayerLog {
public:
    // This frame's players at t seconds: ids new since the last frame join,
    // ids gone leave.
    void add(double t, std::span<const PlayerFrame> players);

    // Ids that joined so far.
    std::size_t joined() const { return joined_; }

    // CSV: t_s,event,id, event joined or left. Creates the parent folder.
    // Throws std::runtime_error if it cannot write.
    void write(const std::filesystem::path& csv) const;

private:
    struct Event {
        double t;
        bool joined;
        int id;
    };
    std::vector<int> last_, current_;  // ids of the last and this frame, reused
    std::vector<Event> events_;
    std::size_t joined_ = 0;
};

}  // namespace signstream
