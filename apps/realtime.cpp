// Live sign recognition (P6): camera frames on their own thread, newest only
// (#32) -> each player's hand features (#33, #67: up to 3 people who stood still
// 0.5 s) -> classifier, single-time activation per player, combos (#34) ->
// overlay (#35): each player's top label, the last sign or combo fired. A fired
// sign or combo with a clip in assets/ plays it full screen, looping, until q; meanwhile
// nothing is processed, the camera thread only keeps its newest frame.
// Measuring only, off by default so a live run keeps nothing per frame: with
// --log, each frame's stage timestamps go to data/latency/<UTC time>.csv on exit
// (#36), players joining and leaving to <UTC time>-players.csv (#67), and no
// clip plays, so a replayed video runs to its end unattended (#38).
//
//   realtime [--log] [camera index | video]     q or Esc quits (q closes a clip)

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <format>
#include <iterator>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include "signstream/io/latest_frame.h"
#include "signstream/labels.h"
#include "signstream/pipeline/activation.h"
#include "signstream/pipeline/classifier.h"
#include "signstream/pipeline/combo.h"
#include "signstream/pipeline/latency_log.h"
#include "signstream/pipeline/player_features.h"
#include "signstream/pipeline/player_log.h"
#include "signstream/ui/overlay.h"

namespace {

constexpr double kShowEvent = 2;      // s a fired sign or combo stays on screen

// The clip of each sign or combo that has one, in assets/ (local only, not in git).
constexpr std::array<std::pair<std::string_view, std::string_view>, 9> kClips{{
    {"unlimited_void", "Unlimited_Void.mp4"},
    {"malevolent_shrine", "Malevolent_Shrine.mp4"},
    {"chimera_shadow_garden", "Chimera_Shadow_Garden.mp4"},
    {"coffin_of_the_iron_mountain", "Coffin_of_the_Iron_Mountain.mp4"},
    {"divine_dogs", "Divine_Dog.mp4"},
    {"nue", "Nue.mp4"},
    {"mahoraga", "Mahoraga.mp4"},
    {"triple_domain", "Triple_Domain_Expansion.mp4"},
    {"self_embodiment", "Self-Embodiment_of_Perfection.mp4"},
}};

// Plays clip in a full-screen window, fitted (black bars), looping until q.
void play_clip(const std::filesystem::path& clip) {
    cv::VideoCapture cap(clip.string());
    const double fps = cap.get(cv::CAP_PROP_FPS);
    const int delay = fps > 0 ? static_cast<int>(1000 / fps) : 33;
    cv::namedWindow("clip", cv::WINDOW_NORMAL);
    cv::setWindowProperty("clip", cv::WND_PROP_FULLSCREEN, cv::WINDOW_FULLSCREEN);
    const cv::Size size = cv::getWindowImageRect("clip").size();  // the screen's
    cv::Mat frame, shown(size, CV_8UC3, cv::Scalar::all(0));
    while (cap.read(frame) || (cap.set(cv::CAP_PROP_POS_FRAMES, 0) && cap.read(frame))) {
        const double scale = std::min(double(size.width) / frame.cols, double(size.height) / frame.rows);
        const cv::Size fit(int(frame.cols * scale), int(frame.rows * scale));
        cv::resize(frame, shown(cv::Rect((size.width - fit.width) / 2, (size.height - fit.height) / 2,
                                         fit.width, fit.height)),
                   fit, 0, 0, cv::INTER_AREA);
        cv::imshow("clip", shown);
        if (cv::waitKey(delay) == 'q') {
            break;
        }
    }
    cv::destroyWindow("clip");
}

struct PlayerActivation {
    int id;
    signstream::Activation activation;
};

}  // namespace

int main(int argc, char** argv) {
    using namespace signstream;
    using Clock = LatestFrame::Clock;
    const bool logging = argc > 1 && std::string_view(argv[1]) == "--log";
    if (argc > 2 + logging) {
        std::fprintf(stderr, "usage: realtime [--log] [camera index | video]\n");
        return 2;
    }
    try {
        const std::string arg = argc == 2 + logging ? argv[1 + logging] : "0";
        std::optional<LatestFrame> source;  // not movable: its thread points at it
        if (arg.find_first_not_of("0123456789") == std::string::npos) {
            source.emplace(std::stoi(arg));
        } else {
            source.emplace(arg);
        }
        const std::filesystem::path root = SIGNSTREAM_SOURCE_DIR;
        PlayerFeatures features(root / "models");
        Classifier classifier(root / "models" / "classifier.onnx");
        std::vector<PlayerActivation> activations;  // of the players in view
        ComboDecoder combos;
        std::string_view event;  // the last sign or combo fired, at event_t s
        double event_t = -kShowEvent;
        std::string labels, shown_event;  // overlay lines, reused
        std::vector<std::pair<std::string_view, std::filesystem::path>> clips;  // the ones found
        for (const auto& [name, file] : kClips) {
            if (std::filesystem::is_regular_file(root / "assets" / file)) {
                clips.emplace_back(name, root / "assets" / file);
            } else {
                std::fprintf(stderr, "no clip for %.*s: assets/%.*s\n", int(name.size()), name.data(),
                             int(file.size()), file.data());
            }
        }
        const std::filesystem::path* clip = nullptr;  // to play after this frame
        std::optional<LatencyLog> log;  // with --log only
        std::optional<PlayerLog> player_log;
        if (logging) {
            log.emplace();
            player_log.emplace();
        }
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
            const double t = std::chrono::duration<double>(captured - first).count();
            const auto players = features.run(frame, t);
            if (player_log) {
                player_log->add(t, players);
            }
            const Clock::time_point now = stamps[LatencyLog::kFeatures] = Clock::now();
            const auto probs = classifier.run(players);
            std::erase_if(activations, [&](const PlayerActivation& a) {
                return std::ranges::none_of(players, [&](const PlayerFrame& p) { return p.id == a.id; });
            });
            labels.clear();
            for (std::size_t i = 0; i < players.size(); ++i) {
                auto it = std::ranges::find(activations, players[i].id, &PlayerActivation::id);
                if (it == activations.end()) {
                    it = activations.insert(it, {players[i].id, Activation(classifier.tau())});
                }
                const std::size_t top = std::ranges::max_element(probs[i]) - probs[i].begin();
                std::format_to(std::back_inserter(labels), "P{} {} {:.2f}  ", players[i].id, kLabels[top],
                               probs[i][top]);
                if (const auto fired = it->activation.step(probs[i])) {
                    if (const auto name = combos.add(*fired)) {
                        event = *name;
                        event_t = t;
                        const auto c = std::ranges::find(clips, event, &decltype(clips)::value_type::first);
                        clip = c == clips.end() ? nullptr : &c->second;
                    }
                }
            }
            stamps[LatencyLog::kClassified] = Clock::now();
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
            draw_status(frame, labels, 1);
            if (t - event_t < kShowEvent) {
                shown_event.assign(">> ").append(event);
                draw_status(frame, shown_event, 2);
            }
            cv::imshow("SignStream", frame);
            ++shown;
            // Draws the window without waiting: waitKey(1) sleeps until a Windows
            // timer tick, ~10 ms per frame (bench/realtime.md).
            const int key = cv::pollKey();
            if (log) {
                stamps[LatencyLog::kDisplayed] = Clock::now();
                log->add(stamps);
            }
            if (key == 'q' || key == 27) {
                break;
            }
            if (clip && !logging) {
                play_clip(*clip);
                clip = nullptr;
                event_t = -kShowEvent;  // shown by the clip
            }
        }
        std::printf("frames shown: %zu, dropped: %zu\n", shown, source->dropped());
        if (logging) {
            const std::string stamp = std::format(
                "{:%Y%m%d-%H%M%S}", std::chrono::floor<std::chrono::seconds>(std::chrono::system_clock::now()));
            const std::filesystem::path csv = root / "data" / "latency" / (stamp + ".csv");
            const std::filesystem::path players_csv = root / "data" / "latency" / (stamp + "-players.csv");
            log->write(csv);
            player_log->write(players_csv);
            // Ids beyond the people in view are ID switches.
            std::printf("player ids: %zu\nlatency: %s\nplayers: %s\n", player_log->joined(),
                        csv.string().c_str(), players_csv.string().c_str());
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
