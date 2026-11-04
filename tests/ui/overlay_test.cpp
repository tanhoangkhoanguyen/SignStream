#include "signstream/ui/overlay.h"

#include <gtest/gtest.h>

#include <array>

namespace signstream {

// Slot 0 present at (20 + i, 30), slot 1 absent at (60 + i, 30): only slot 0 is
// drawn, in red.
TEST(Overlay, DrawsOnlyPresentHands) {
    std::array<float, kFrameFloats> frame{};
    for (std::size_t i = 0; i < kLandmarks; ++i) {
        float* p = &frame[i * kChannels];
        p[0] = 20.f + i, p[1] = 30, p[3] = 1;
        p = &frame[kHandFloats + i * kChannels];
        p[0] = 60.f + i, p[1] = 30, p[3] = 0;
    }
    cv::Mat image(64, 100, CV_8UC3, cv::Scalar::all(0));
    draw_hands(image, frame);
    EXPECT_EQ(image.at<cv::Vec3b>(30, 20), cv::Vec3b(0, 0, 255));
    EXPECT_EQ(image.at<cv::Vec3b>(30, 70), cv::Vec3b(0, 0, 0));
}

}  // namespace signstream
