#include "signstream/io/shards.h"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <utility>

#include "signstream/io/npy.h"

namespace signstream {

namespace fs = std::filesystem;

namespace {

std::string shard_name(int i) {
    char name[32];
    std::snprintf(name, sizeof(name), "shard_%03d.npy", i);
    return name;
}

// One past the highest shard_NNN.npy in dir, or 0.
int next_shard(const fs::path& dir) {
    int next = 0;
    for (const auto& entry : fs::directory_iterator(dir)) {
        const std::string name = entry.path().filename().string();
        if (name.starts_with("shard_") && name.ends_with(".npy")) {
            next = std::max(next, std::stoi(name.substr(6, name.size() - 10)) + 1);
        }
    }
    return next;
}

}  // namespace

ShardWriter::ShardWriter(fs::path out_dir, std::size_t shard_bytes)
    : out_dir_(std::move(out_dir)),
      buf_(shard_bytes / sizeof(float) / kFrameFloats * kFrameFloats) {
    fs::create_directories(out_dir_);
    shard_ = next_shard(out_dir_);
    std::ifstream index(out_dir_ / "index.csv");
    std::string line;
    std::getline(index, line);  // header
    while (std::getline(index, line)) {
        ids_.insert(line.substr(0, line.find(',')));
    }
}

void ShardWriter::add(const std::string& take_id, std::span<const float> frames) {
    if (frames.size() % kFrameFloats != 0) {
        throw std::invalid_argument(take_id + ": size is not a whole number of frames");
    }
    if (frames.size() > buf_.size()) {
        throw std::invalid_argument(take_id + ": take does not fit in one shard");
    }
    if (!ids_.insert(take_id).second) {
        throw std::invalid_argument("duplicate take_id " + take_id);
    }
    if ((frames_ * kFrameFloats) + frames.size() > buf_.size()) {
        flush();
    }
    rows_.push_back({take_id, frames_, frames.size() / kFrameFloats});
    std::ranges::copy(frames, buf_.begin() + static_cast<std::ptrdiff_t>(frames_ * kFrameFloats));
    frames_ += frames.size() / kFrameFloats;
}

void ShardWriter::close() { flush(); }

void ShardWriter::flush() {
    if (frames_ == 0) {
        return;
    }
    // Write to a temp file and rename, so a shard on disk is always complete.
    const std::string name = shard_name(shard_);
    const fs::path tmp = out_dir_ / (name + ".tmp");
    {
        std::ofstream out(tmp, std::ios::binary);
        const std::size_t shape[] = {frames_, 2, 21, 4};
        write_npy(out, std::span(buf_).first(frames_ * kFrameFloats), shape);
        if (!out.flush()) {
            throw std::runtime_error("cannot write " + tmp.string());
        }
    }
    fs::rename(tmp, out_dir_ / name);

    const fs::path index = out_dir_ / "index.csv";
    const bool header = !fs::exists(index);
    std::ofstream out(index, std::ios::app | std::ios::binary);  // '\n' on every OS
    if (header) {
        out << "take_id,shard,offset,length\n";
    }
    for (const Row& r : rows_) {
        out << r.take_id << ',' << name << ',' << r.offset << ',' << r.length << '\n';
    }
    if (!out.flush()) {
        throw std::runtime_error("cannot write " + index.string());
    }
    rows_.clear();
    frames_ = 0;
    ++shard_;
}

}  // namespace signstream
