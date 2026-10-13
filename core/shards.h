#pragma once

#include <cstddef>
#include <filesystem>
#include <span>
#include <string>
#include <unordered_set>
#include <vector>

namespace signstream {

inline constexpr std::size_t kFrameFloats = 2 * 21 * 4;  // one (2, 21, 4) frame
inline constexpr std::size_t kShardBytes = 64 << 20;      // FORMAT.md: at most 64 MB

// Packs takes into shard_NNN.npy files of whole takes plus index.csv
// (docs/FORMAT.md, Storage). Appends to an existing directory: numbering
// continues after the last shard, and a shard's index rows are appended only
// once the shard is on disk. Call close() to write the last shard; without it
// (e.g. on a crash) the takes still in the buffer are simply not indexed.
class ShardWriter {
public:
    explicit ShardWriter(std::filesystem::path out_dir, std::size_t shard_bytes = kShardBytes);

    // frames: (T, 2, 21, 4) float32, C order. Throws std::invalid_argument on a
    // bad size, a take longer than one shard, or a take_id already added
    // (in this run or already in index.csv).
    void add(const std::string& take_id, std::span<const float> frames);
    void close();

    // True if the take is in index.csv or added in this run (to resume).
    bool contains(const std::string& take_id) const { return ids_.contains(take_id); }

private:
    struct Row {
        std::string take_id;
        std::size_t offset, length;
    };
    void flush();

    std::filesystem::path out_dir_;
    std::vector<float> buf_;  // one shard, reused
    std::size_t frames_ = 0;  // frames in buf_
    int shard_ = 0;
    std::vector<Row> rows_;   // takes in buf_
    std::unordered_set<std::string> ids_;
};

}  // namespace signstream
