// Live sign recognition (P6): camera frames on their own thread, newest only
// (#32) -> hand features (#33) -> overlay (#35). The classifier comes with #34.
//
//   realtime [camera index | video]     q or Esc quits

#include <array>
#include <chrono>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <optional>
#include <string>

#include <opencv2/highgui.hpp>

#include "signstream/io/latest_frame.h"
#include "signstream/pipeline/frame_features.h"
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
        FrameFeatures features(std::filesystem::path(SIGNSTREAM_SOURCE_DIR) / "models");
        std::array<float, kFeatures> input;
        cv::Mat frame;
        Clock::time_point captured, last{};
        double fps = 0;  // smoothed over the frames shown
        std::array<char, 64> text;
        std::string status;
        std::size_t shown = 0;
        while (source->next(frame, captured)) {
            const std::size_t hands = features.run(frame, input);
            draw_hands(frame, features.raw());
            const Clock::time_point now = Clock::now();
            if (last != Clock::time_point{}) {
                const double rate = 1 / std::chrono::duration<double>(now - last).count();
                fps = fps == 0 ? rate : 0.9 * fps + 0.1 * rate;
            }
            last = now;
            const double latency_ms = std::chrono::duration<double, std::milli>(now - captured).count();
            std::snprintf(text.data(), text.size(), "%.0f fps  %.0f ms  %zu hands", fps, latency_ms, hands);
            status.assign(text.data());
            draw_status(frame, status);
            cv::imshow("SignStream", frame);
            ++shown;
            const int key = cv::waitKey(1);
            if (key == 'q' || key == 27) {
                break;
            }
        }
        std::printf("frames shown: %zu, dropped: %zu\n", shown, source->dropped());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
