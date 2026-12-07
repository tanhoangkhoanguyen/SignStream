#include "signstream/pipeline/latency_log.h"

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <sstream>

namespace signstream {
namespace {

namespace fs = std::filesystem;

// Stamps become ms since the first capture, one row per frame, in stamp order.
TEST(LatencyLog, WritesMsSinceFirstCapture) {
    using std::chrono::milliseconds;
    const LatencyLog::Clock::time_point t0{std::chrono::seconds(100)};
    LatencyLog log;
    log.add({t0, t0 + milliseconds(20), t0 + milliseconds(21), t0 + milliseconds(25)});
    log.add({t0 + milliseconds(33), t0 + milliseconds(50), t0 + milliseconds(52), t0 + milliseconds(56)});
    const fs::path csv = fs::temp_directory_path() / "signstream_latency" / "run.csv";
    log.write(csv);
    std::ifstream in(csv);
    std::stringstream text;
    text << in.rdbuf();
    in.close();
    fs::remove_all(csv.parent_path());
    EXPECT_EQ(text.str(),
              "frame,captured_ms,features_ms,classified_ms,displayed_ms\n"
              "0,0,20,21,25\n"
              "1,33,50,52,56\n");
}

}  // namespace
}  // namespace signstream
