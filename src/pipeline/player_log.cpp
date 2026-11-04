#include "signstream/pipeline/player_log.h"

#include <algorithm>
#include <fstream>
#include <stdexcept>
#include <utility>

namespace signstream {

void PlayerLog::add(double t, std::span<const PlayerFrame> players) {
    current_.clear();
    for (const PlayerFrame& p : players) {
        current_.push_back(p.id);
        if (std::ranges::find(last_, p.id) == last_.end()) {
            events_.push_back({t, true, p.id});
            ++joined_;
        }
    }
    for (const int id : last_) {
        if (std::ranges::find(current_, id) == current_.end()) {
            events_.push_back({t, false, id});
        }
    }
    std::swap(last_, current_);
}

void PlayerLog::write(const std::filesystem::path& csv) const {
    std::filesystem::create_directories(csv.parent_path());
    std::ofstream out(csv);
    out << "t_s,event,id\n";
    for (const Event& e : events_) {
        out << e.t << ',' << (e.joined ? "joined" : "left") << ',' << e.id << '\n';
    }
    if (!out.flush()) {
        throw std::runtime_error("cannot write " + csv.string());
    }
}

}  // namespace signstream
