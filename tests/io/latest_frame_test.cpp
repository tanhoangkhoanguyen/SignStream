#include "signstream/io/latest_frame.h"

#include <gtest/gtest.h>

#include <chrono>
#include <filesystem>
#include <string>
#include <thread>

#include <opencv2/core.hpp>
#include <opencv2/videoio.hpp>

namespace signstream {
namespace {

namespace fs = std::filesystem;
using Clock = LatestFrame::Clock;

// A HuffYUV video whose frame i has gray level 8 i; one file per test so ctest
// can run them in parallel.
std::string write_video(int frames, double fps) {
    const std::string path =
        (fs::temp_directory_path() /
         ("signstream_" + std::string(testing::UnitTest::GetInstance()->current_test_info()->name()) + ".avi"))
            .string();
    cv::VideoWriter writer(path, cv::CAP_FFMPEG, cv::VideoWriter::fourcc('H', 'F', 'Y', 'U'), fps,
                           cv::Size(64, 48));
    for (int i = 0; i < frames; ++i) {
        writer.write(cv::Mat(48, 64, CV_8UC3, cv::Scalar::all(i * 8)));
    }
    return path;
}

int index(const cv::Mat& frame) { return static_cast<int>(cv::mean(frame)[0] / 8 + 0.5); }

// A slow reader, standing in for inference: while it is busy the whole video
// plays, and it must then get the last frame, not a queue of old ones.
TEST(LatestFrame, SlowReaderGetsTheNewestFrame) {
    constexpr int kFrames = 30;
    const std::string path = write_video(kFrames, 1000);  // plays in 30 ms
    const Clock::time_point start = Clock::now();
    {
        LatestFrame source(path);
        // Busy reader: wait until every older frame was replaced.
        while (source.dropped() < kFrames - 1u && Clock::now() < start + std::chrono::seconds(10)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        cv::Mat frame;
        Clock::time_point captured;
        EXPECT_TRUE(source.next(frame, captured));
        EXPECT_EQ(index(frame), kFrames - 1);
        EXPECT_GT(captured, start);
        EXPECT_FALSE(source.next(frame, captured));
        EXPECT_EQ(source.dropped(), kFrames - 1u);
    }  // closes the file
    fs::remove(path);
}

// A file plays at its frame rate, as a camera would: a fast reader gets every
// frame, in order, and the last one no sooner than the take's duration.
TEST(LatestFrame, FilePlaysAtItsFrameRate) {
    constexpr int kFrames = 10;
    constexpr double kFps = 10;  // 100 ms per frame: a slow test machine still keeps up
    const std::string path = write_video(kFrames, kFps);
    {
        LatestFrame source(path);
        cv::Mat frame;
        Clock::time_point first, captured;
        int frames = 0;
        while (source.next(frame, captured)) {
            EXPECT_EQ(index(frame), frames);
            first = frames++ == 0 ? captured : first;
        }
        EXPECT_EQ(frames, kFrames);
        EXPECT_EQ(source.dropped(), 0u);
        EXPECT_GE(captured - first, std::chrono::duration<double>((kFrames - 1) / kFps));
    }
    fs::remove(path);
}

}  // namespace
}  // namespace signstream
