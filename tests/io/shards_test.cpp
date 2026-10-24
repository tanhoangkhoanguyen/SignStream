#include "signstream/io/shards.h"

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "signstream/io/npy.h"

namespace signstream {
namespace {

namespace fs = std::filesystem;

constexpr std::size_t kCap = 10;  // frames per shard in these tests
constexpr std::size_t kCapBytes = kCap * kFrameFloats * sizeof(float);

// Frames of take t, all set to t + frame / 100 so every frame is unique.
std::vector<float> take(int t, std::size_t length) {
    std::vector<float> f(length * kFrameFloats);
    for (std::size_t i = 0; i < f.size(); ++i) {
        f[i] = static_cast<float>(t) + static_cast<float>(i / kFrameFloats) / 100.0f;
    }
    return f;
}

std::string read_text(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), {});
}

NpyArray read_shard(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    return read_npy(in);
}

class ShardsTest : public ::testing::Test {
protected:
    void SetUp() override {
        dir_ = fs::temp_directory_path() /
               ("signstream_" + std::string(testing::UnitTest::GetInstance()->current_test_info()->name()));
        fs::remove_all(dir_);
    }
    void TearDown() override { fs::remove_all(dir_); }
    fs::path dir_;
};

TEST_F(ShardsTest, PacksWholeTakesUpToTheCap) {
    const std::vector<std::size_t> lengths = {4, 6, 1, 9, 1, 10};  // exact fits and one overflow
    ShardWriter w(dir_, kCapBytes);
    for (int t = 0; t < 6; ++t) {
        w.add("t" + std::to_string(t), take(t, lengths[t]));
    }
    w.close();
    EXPECT_EQ(read_text(dir_ / "index.csv"),
              "take_id,shard,offset,length\n"
              "t0,shard_000.npy,0,4\nt1,shard_000.npy,4,6\n"
              "t2,shard_001.npy,0,1\nt3,shard_001.npy,1,9\n"
              "t4,shard_002.npy,0,1\nt5,shard_003.npy,0,10\n");
    const NpyArray s1 = read_shard(dir_ / "shard_001.npy");
    EXPECT_EQ(s1.shape, (std::vector<std::size_t>{10, 2, 21, 4}));
    std::vector<float> expected = take(2, 1);
    const std::vector<float> t3 = take(3, 9);
    expected.insert(expected.end(), t3.begin(), t3.end());
    EXPECT_EQ(s1.data, expected);
    EXPECT_FALSE(fs::exists(dir_ / "shard_004.npy"));
}

TEST_F(ShardsTest, WithoutCloseTheBufferedTakesAreNotIndexed) {
    {
        ShardWriter w(dir_, kCapBytes);
        w.add("a", take(0, 6));
        w.add("b", take(1, 6));  // flushes "a"
    }
    EXPECT_EQ(read_text(dir_ / "index.csv"), "take_id,shard,offset,length\na,shard_000.npy,0,6\n");
    EXPECT_FALSE(fs::exists(dir_ / "shard_001.npy"));
}

TEST_F(ShardsTest, AppendsToAnExistingDirectory) {
    for (const char* id : {"a", "b"}) {
        ShardWriter w(dir_, kCapBytes);
        w.add(id, take(0, 2));
        w.close();
    }
    EXPECT_EQ(read_text(dir_ / "index.csv"),
              "take_id,shard,offset,length\na,shard_000.npy,0,2\nb,shard_001.npy,0,2\n");
}

TEST_F(ShardsTest, ResumeKnowsIndexedTakesOnly) {
    {
        ShardWriter w(dir_, kCapBytes);
        w.add("a", take(0, 6));
        w.add("b", take(1, 6));  // flushes "a"; "b" is lost with no close()
    }
    ShardWriter w(dir_, kCapBytes);
    EXPECT_TRUE(w.contains("a"));
    EXPECT_FALSE(w.contains("b"));
    EXPECT_FALSE(w.contains("take_id"));  // the header is not a take
    EXPECT_THROW(w.add("a", take(0, 1)), std::invalid_argument);
    w.add("b", take(1, 6));
    EXPECT_TRUE(w.contains("b"));
}

TEST_F(ShardsTest, RejectsBadTakes) {
    ShardWriter w(dir_, kCapBytes);
    EXPECT_THROW(w.add("partial", std::vector<float>(kFrameFloats + 1)), std::invalid_argument);
    EXPECT_THROW(w.add("long", take(0, kCap + 1)), std::invalid_argument);
    w.add("a", take(0, 1));
    EXPECT_THROW(w.add("a", take(0, 1)), std::invalid_argument);
}

}  // namespace
}  // namespace signstream
