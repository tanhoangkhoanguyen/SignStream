#include "signstream/io/decoder.h"

#include <gtest/gtest.h>

#include <chrono>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/videoio.hpp>

#include "signstream/io/prefetch_decoder.h"

namespace signstream {
namespace {

namespace fs = std::filesystem;

constexpr int kFrames = 7;
constexpr double kFps = 30.0;
constexpr int kStep = 30;  // frame i is filled with gray level i * kStep

class DecoderTest : public ::testing::Test {
protected:
    // A lossless HuffYUV video (the recorder's codec), one per test so ctest
    // can run them in parallel.
    void SetUp() override {
        path_ = (fs::temp_directory_path() /
                 ("signstream_" + std::string(testing::UnitTest::GetInstance()->current_test_info()->name()) +
                  ".avi")).string();
        cv::VideoWriter writer(path_, cv::CAP_FFMPEG, cv::VideoWriter::fourcc('H', 'F', 'Y', 'U'), kFps,
                               cv::Size(64, 48));
        ASSERT_TRUE(writer.isOpened());
        for (int i = 0; i < kFrames; ++i) {
            writer.write(cv::Mat(48, 64, CV_8UC3, cv::Scalar::all(i * kStep)));
        }
    }
    void TearDown() override { fs::remove(path_); }

    // Index of each frame returned, from its gray level.
    template <class D = Decoder>
    std::vector<int> decode(int stride) const {
        D decoder(path_, stride);
        std::this_thread::sleep_for(std::chrono::milliseconds(50));  // a PrefetchDecoder fills up
        std::vector<int> frames;
        cv::Mat frame;
        while (decoder.next(frame)) {
            frames.push_back(static_cast<int>(cv::mean(frame)[0] / kStep + 0.5));
        }
        EXPECT_FALSE(decoder.next(frame));
        return frames;
    }

    std::string path_;
};

TEST_F(DecoderTest, ReadsEveryFrameInOrder) {
    EXPECT_EQ(decode(1), (std::vector<int>{0, 1, 2, 3, 4, 5, 6}));
    Decoder decoder(path_);
    EXPECT_EQ(decoder.frame_count(), kFrames);
    EXPECT_DOUBLE_EQ(decoder.fps(), kFps);
}

TEST_F(DecoderTest, StrideKeepsEveryNthFrameFromTheFirst) {
    EXPECT_EQ(decode(2), (std::vector<int>{0, 2, 4, 6}));  // ceil(7 / 2)
    EXPECT_EQ(decode(3), (std::vector<int>{0, 3, 6}));
    EXPECT_EQ(decode(7), (std::vector<int>{0}));
    EXPECT_EQ(decode(8), (std::vector<int>{0}));
}

TEST_F(DecoderTest, NextReusesTheCallersBuffer) {
    Decoder decoder(path_);
    cv::Mat frame;
    ASSERT_TRUE(decoder.next(frame));
    const uchar* data = frame.data;
    ASSERT_TRUE(decoder.next(frame));
    EXPECT_EQ(frame.data, data);
}

TEST_F(DecoderTest, StaysAtTheEnd) {
    Decoder decoder(path_, 3);
    cv::Mat frame;
    for (int i = 0; i < 3; ++i) {
        ASSERT_TRUE(decoder.next(frame));
    }
    EXPECT_FALSE(decoder.next(frame));
    EXPECT_FALSE(decoder.next(frame));
}

TEST_F(DecoderTest, RejectsBadInput) {
    EXPECT_THROW(Decoder(path_ + ".missing"), std::runtime_error);
    EXPECT_THROW(Decoder(path_, 0), std::invalid_argument);
}

// More frames than the queue holds: the thread must wait for the reader, not
// overwrite unread frames, and stop when the reader leaves early.
TEST_F(DecoderTest, PrefetchGivesTheSameFrames) {
    static_assert(kFrames > kPrefetchFrames);
    EXPECT_EQ(decode<PrefetchDecoder>(1), decode(1));
    EXPECT_EQ(decode<PrefetchDecoder>(2), decode(2));
    PrefetchDecoder early(path_, 1);
    cv::Mat frame;
    ASSERT_TRUE(early.next(frame));
    EXPECT_THROW(PrefetchDecoder(path_ + ".missing", 1), std::runtime_error);
}

TEST(CameraDecoderTest, RejectsBadInput) {
    EXPECT_THROW(Decoder(0, 0), std::invalid_argument);  // before opening the camera
    EXPECT_THROW(Decoder(99), std::runtime_error);
}

}  // namespace
}  // namespace signstream
