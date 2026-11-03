// Live sign recognition (P6): camera frames on their own thread, newest only
// (#32) -> each player's hand features (#33, #67: up to 3 people who stood still
// 0.5 s) -> overlay (#35). The classifier comes with #34.
// Each frame's stage timestamps go to data/latency/<UTC time>.csv on exit (#36).
//
//   realtime [camera index | video]     q or Esc quits

#include <array>
#include <chrono>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <format>
#include <optional>
#include <string>

#include <opencv2/highgui.hpp>

#include "signstream/io/latest_frame.h"
#include "signstream/pipeline/latency_log.h"
#include "signstream/pipeline/player_features.h"
#include "signstream/ui/overlay.h"

int main(int argc, char** argv) {
    using namespace signstream;
    using Clock = LatestFrame::Clock;
    if (argc > 2) {
        std::fprintf(stderr, "usage: realtime [camera index | video]\n");
        return 2;
    }
    try {
        const std::string arg = argc == 2 ? argv[1] : "0";
        std::optional<LatestFrame> source;  // not movable: its thread points at it
        if (arg.find_first_not_of("0123456789") == std::string::npos) {
            source.emplace(std::stoi(arg));
        } else {
            source.emplace(arg);
        }
        const std::filesystem::path root = SIGNSTREAM_SOURCE_DIR;
        PlayerFeatures features(root / "models");
        LatencyLog log;
        LatencyLog::Frame stamps;
        cv::Mat frame;
        Clock::time_point captured, first{}, last{};
        double fps = 0;  // smoothed over the frames shown
        std::array<char, 64> text;
        std::string status;
        std::size_t shown = 0;
        while (source->next(frame, captured)) {
            stamps[LatencyLog::kCaptured] = captured;
            if (first == Clock::time_point{}) {
                first = captured;
            }
            const auto players =
                features.run(frame, std::chrono::duration<double>(captured - first).count());
            const Clock::time_point now = stamps[LatencyLog::kFeatures] = Clock::now();
            std::size_t hands = 0;
            for (const PlayerFrame& p : players) {
                draw_hands(frame, p.raw);
                hands += p.hands;
            }
            if (last != Clock::time_point{}) {
                const double rate = 1 / std::chrono::duration<double>(now - last).count();
                fps = fps == 0 ? rate : 0.9 * fps + 0.1 * rate;
            }
            last = now;
            const double latency_ms = std::chrono::duration<double, std::milli>(now - captured).count();
            std::snprintf(text.data(), text.size(), "%.0f fps  %.0f ms  %zu players  %zu hands", fps,
                          latency_ms, players.size(), hands);
            status.assign(text.data());
            draw_status(frame, status);
            cv::imshow("SignStream", frame);
            ++shown;
            // Draws the window without waiting: waitKey(1) sleeps until a Windows
            // timer tick, ~10 ms per frame (bench/realtime.md).
            const int key = cv::pollKey();
            stamps[LatencyLog::kDisplayed] = Clock::now();
            log.add(stamps);
            if (key == 'q' || key == 27) {
                break;
            }
        }
        const std::filesystem::path csv =
            root / "data" / "latency" /
            std::format("{:%Y%m%d-%H%M%S}.csv",
                        std::chrono::floor<std::chrono::seconds>(std::chrono::system_clock::now()));
        log.write(csv);
        std::printf("frames shown: %zu, dropped: %zu\nlatency: %s\n", shown, source->dropped(),
                    csv.string().c_str());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
