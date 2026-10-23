// Extracts every manifest take to raw-pixel landmark shards (docs/FORMAT.md),
// one take at a time (#25). Takes already in the output index are skipped, so
// a stopped run resumes. Manifest paths are relative to the repo root.
//
//   extract [--manifest data/manifest.csv] [--out data/landmarks] [--stride 1]

#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/extract.h"
#include "core/hand_tracker.h"
#include "core/shards.h"

namespace fs = std::filesystem;

namespace {

// (take_id, path) per manifest row. build_manifest.py writes no quoted fields.
std::vector<std::pair<std::string, std::string>> read_manifest(const fs::path& csv) {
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
    std::vector<std::pair<std::string, std::string>> takes;
    for (std::size_t r = 1; r < rows.size(); ++r) {
        takes.emplace_back(rows[r].at(id), rows[r].at(path));
    }
    return takes;
}

}  // namespace

int main(int argc, char** argv) {
    using namespace signstream;
    const fs::path root = SIGNSTREAM_SOURCE_DIR;
    fs::path manifest = root / "data" / "manifest.csv", out = root / "data" / "landmarks";
    int stride = 1;
    try {
        for (int i = 1; i < argc; i += 2) {
            const std::string flag = argv[i];
            if (i + 1 < argc && flag == "--manifest") {
                manifest = argv[i + 1];
            } else if (i + 1 < argc && flag == "--out") {
                out = argv[i + 1];
            } else if (i + 1 < argc && flag == "--stride") {
                stride = std::stoi(argv[i + 1]);
            } else {
                std::fprintf(stderr, "usage: extract [--manifest csv] [--out dir] [--stride n]\n");
                return 2;
            }
        }
        const auto takes = read_manifest(manifest);
        HandTracker tracker(root / "models");
        ShardWriter writer(out);
        std::vector<float> frames;  // reused across takes
        std::size_t done = 0;
        for (const auto& [take_id, path] : takes) {
            if (writer.contains(take_id)) {
                continue;
            }
            extract_take((root / path).string(), stride, tracker, frames);
            writer.add(take_id, frames);
            std::printf("[%zu/%zu] %s\n", ++done, takes.size(), take_id.c_str());
        }
        writer.close();
        std::printf("extracted %zu takes, %zu already in %s\n", done, takes.size() - done,
                    out.string().c_str());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
