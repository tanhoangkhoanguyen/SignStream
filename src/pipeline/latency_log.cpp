#include "signstream/pipeline/latency_log.h"

#include <fstream>
#include <stdexcept>

namespace signstream {

void LatencyLog::write(const std::filesystem::path& csv) const {
    std::filesystem::create_directories(csv.parent_path());
    std::ofstream out(csv);
    out << "frame";
    for (const char* name : kNames) {
        out << ',' << name << "_ms";
    }
    out << '\n';
    const Clock::time_point start = frames_.empty() ? Clock::time_point{} : frames_[0][kCaptured];
    for (std::size_t f = 0; f < frames_.size(); ++f) {
        out << f;
        for (const Clock::time_point t : frames_[f]) {
            out << ',' << std::chrono::duration<double, std::milli>(t - start).count();
        }
        out << '\n';
    }
    if (!out.flush()) {
        throw std::runtime_error("cannot write " + csv.string());
    }
}

}  // namespace signstream
