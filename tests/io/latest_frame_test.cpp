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

// A slow reader, standing in for inference: while it is busy the whole video is
// decoded, and it must then get the last frame, not a queue of old ones.
TEST(LatestFrame, SlowReaderGetsTheNewestFrame) {
    constexpr int kFrames = 30;
    const std::string path = (fs::temp_directory_path() / "signstream_latest_frame.avi").string();
    {
        cv::VideoWriter writer(path, cv::CAP_FFMPEG, cv::VideoWriter::fourcc('H', 'F', 'Y', 'U'), 30,
                               cv::Size(64, 48));
        ASSERT_TRUE(writer.isOpened());
        for (int i = 0; i < kFrames; ++i) {
            writer.write(cv::Mat(48, 64, CV_8UC3, cv::Scalar::all(i * 8)));
        }
    }
    const LatestFrame::Clock::time_point start = LatestFrame::Clock::now();
    {
        LatestFrame source(path);
        // Busy reader: wait until every older frame was replaced.
        const auto deadline = start + std::chrono::seconds(10);
        while (source.dropped() < kFrames - 1u && LatestFrame::Clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        cv::Mat frame;
        LatestFrame::Clock::time_point captured;
        EXPECT_TRUE(source.next(frame, captured));
        EXPECT_EQ(static_cast<int>(cv::mean(frame)[0] / 8 + 0.5), kFrames - 1);
        EXPECT_GT(captured, start);
        EXPECT_FALSE(source.next(frame, captured));
        EXPECT_EQ(source.dropped(), kFrames - 1u);
    }  // closes the file
    fs::remove(path);
}

}  // namespace
}  // namespace signstream
