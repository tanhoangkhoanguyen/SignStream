// Runs the C++ hand tracker (VIDEO mode) on a take: logs each change in the
// hand count (hands lost / found) and how often the palm detector ran (#20).
//
//   track <video>                        every frame of the file
//   track --camera <seconds> [index]     live webcam, nothing saved

#include <cmath>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "signstream/io/decoder.h"
#include "signstream/vision/hand_tracker.h"

int main(int argc, char** argv) {
    using namespace signstream;
    const bool camera = argc >= 3 && std::string(argv[1]) == "--camera";
    if (camera ? argc > 4 : argc != 2) {
        std::fprintf(stderr, "usage: track <video> | track --camera <seconds> [index]\n");
        return 2;
    }
    try {
        std::optional<Decoder> decoder;
        if (camera) {
            decoder.emplace(argc == 4 ? std::stoi(argv[3]) : 0);
        } else {
            decoder.emplace(std::string(argv[1]));
        }
        const long long limit = camera ? std::llround(std::stod(argv[2]) * decoder->fps()) : -1;
        HandTracker tracker(std::filesystem::path(SIGNSTREAM_SOURCE_DIR) / "models");
        cv::Mat frame;
        std::vector<DetectedHand> hands;
        long long n = 0;
        std::size_t last = 0;
        for (; (limit < 0 || n < limit) && decoder->next(frame); ++n) {
            tracker.track(frame, hands);
            if (hands.size() != last) {
                std::printf("frame %lld: %zu -> %zu hands\n", n, last, hands.size());
                last = hands.size();
            }
        }
        const std::size_t runs = tracker.detector_runs();
        std::printf("frames: %lld\npalm detector: %zu frames (%.1f%%)\n", n, runs,
                    n > 0 ? 100.0 * static_cast<double>(runs) / static_cast<double>(n) : 0.0);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
