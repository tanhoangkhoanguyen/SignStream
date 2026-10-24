// Extracts every manifest take to raw-pixel landmark shards (docs/FORMAT.md),
// several takes at once (#28). Takes already in the output index are skipped,
// so a stopped run resumes. Manifest paths are relative to the repo root.
// --profile prints the time per stage (#26).
//
//   extract [--manifest data/manifest.csv] [--out data/landmarks] [--stride 1] [--profile]

#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "signstream/pipeline/extract.h"
#include "signstream/frame.h"
#include "signstream/io/shards.h"
#include "signstream/stage_times.h"

namespace fs = std::filesystem;

namespace {

// The manifest's takes. build_manifest.py writes no quoted fields.
std::vector<signstream::Take> read_manifest(const fs::path& csv) {
    std::ifstream in(csv);
    if (!in) {
        throw std::runtime_error("cannot read manifest " + csv.string());
    }
    std::vector<std::vector<std::string>> rows;
    for (std::string line; std::getline(in, line);) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();  // Python's csv ends rows with \r\n
        }
        std::vector<std::string>& row = rows.emplace_back();
        std::istringstream fields(line);
        for (std::string field; std::getline(fields, field, ',');) {
            row.push_back(field);
        }
    }
    const auto column = [&](const std::string& name) {
        for (std::size_t i = 0; !rows.empty() && i < rows[0].size(); ++i) {
            if (rows[0][i] == name) {
                return i;
            }
        }
        throw std::runtime_error("manifest has no " + name + " column");
    };
    const std::size_t id = column("take_id"), path = column("path");
    std::vector<signstream::Take> takes;
    for (std::size_t r = 1; r < rows.size(); ++r) {
        takes.push_back({rows[r].at(id), rows[r].at(path)});
    }
    return takes;
}

void print_profile(const signstream::StageTimes& times, std::size_t frames) {
    using signstream::StageTimes;
    constexpr const char* kNames[StageTimes::kStageCount] = {"decode", "palm", "landmark", "write"};
    double total = 0;
    for (int s = 0; s < StageTimes::kStageCount; ++s) {
        total += times.seconds(static_cast<StageTimes::Stage>(s));
    }
    std::printf("%-9s %8s %6s %9s\n", "stage", "seconds", "share", "ms/frame");
    for (int s = 0; s < StageTimes::kStageCount; ++s) {
        const double sec = times.seconds(static_cast<StageTimes::Stage>(s));
        std::printf("%-9s %8.2f %5.1f%% %9.3f\n", kNames[s], sec, 100 * sec / total,
                    1000 * sec / static_cast<double>(frames));
    }
}

}  // namespace

int main(int argc, char** argv) {
    using namespace signstream;
    const fs::path root = SIGNSTREAM_SOURCE_DIR;
    fs::path manifest = root / "data" / "manifest.csv", out = root / "data" / "landmarks";
    int stride = 1;
    bool profile = false;
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string flag = argv[i];
            const bool value = i + 1 < argc;
            if (flag == "--profile") {
                profile = true;
            } else if (value && flag == "--manifest") {
                manifest = argv[++i];
            } else if (value && flag == "--out") {
                out = argv[++i];
            } else if (value && flag == "--stride") {
                stride = std::stoi(argv[++i]);
            } else {
                std::fprintf(stderr,
                             "usage: extract [--manifest csv] [--out dir] [--stride n] [--profile]\n");
                return 2;
            }
        }
        const auto takes = read_manifest(manifest);
        ShardWriter writer(out);
        std::vector<Take> todo;
        for (const Take& take : takes) {
            if (!writer.contains(take.id)) {
                todo.push_back({take.id, (root / take.path).string()});
            }
        }
        StageTimes times;
        std::size_t done = 0, total_frames = 0;
        const auto write = [&](const Take& take, const std::vector<float>& frames) {
            const StageTimes::Clock::time_point start = StageTimes::Clock::now();
            writer.add(take.id, frames);
            times.add(StageTimes::kWrite, start);
            total_frames += frames.size() / kFrameFloats;
            std::printf("[%zu/%zu] %s\n", ++done, todo.size(), take.id.c_str());
        };
        extract_takes(todo, stride, root / "models", write, profile ? &times : nullptr);
        const StageTimes::Clock::time_point start = StageTimes::Clock::now();
        writer.close();
        times.add(StageTimes::kWrite, start);
        std::printf("extracted %zu takes, %zu already in %s\n", done, takes.size() - done,
                    out.string().c_str());
        if (profile && total_frames > 0) {
            print_profile(times, total_frames);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
