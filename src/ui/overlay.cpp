#include "signstream/ui/overlay.h"

#include <array>
#include <cmath>
#include <utility>

#include <opencv2/imgproc.hpp>

namespace signstream {
namespace {

// Thumb, 4 fingers, then the palm.
constexpr std::pair<int, int> kConnections[] = {
    {0, 1},   {1, 2},   {2, 3},   {3, 4},   {0, 5},   {5, 6},   {6, 7},
    {7, 8},   {9, 10},  {10, 11}, {11, 12}, {13, 14}, {14, 15}, {15, 16},
    {0, 17},  {17, 18}, {18, 19}, {19, 20}, {5, 9},   {9, 13},  {13, 17},
};
const cv::Scalar kSlotColors[] = {{0, 0, 255}, {255, 128, 0}};  // BGR

}  // namespace

void draw_hands(cv::Mat& image, std::span<const float, kFrameFloats> frame) {
    for (std::size_t slot = 0; slot < 2; ++slot) {
        const float* hand = frame.data() + slot * kHandFloats;
        if (hand[3] == 0) {  // wrist presence
            continue;
        }
        std::array<cv::Point, kLandmarks> points;
        for (std::size_t i = 0; i < kLandmarks; ++i) {
            points[i] = {static_cast<int>(std::lround(hand[i * kChannels])),
                         static_cast<int>(std::lround(hand[i * kChannels + 1]))};
        }
        for (const auto& [a, b] : kConnections) {
            cv::line(image, points[a], points[b], kSlotColors[slot], 1, cv::LINE_AA);
        }
        for (const cv::Point& p : points) {
            cv::circle(image, p, 3, kSlotColors[slot], cv::FILLED);
        }
    }
}

void draw_status(cv::Mat& image, const std::string& text, int line) {
    const cv::Point at(10, 25 + 30 * line);
    cv::putText(image, text, at, cv::FONT_HERSHEY_SIMPLEX, 0.7, {0, 0, 0}, 4, cv::LINE_AA);  // outline
    cv::putText(image, text, at, cv::FONT_HERSHEY_SIMPLEX, 0.7, {255, 255, 255}, 1, cv::LINE_AA);
}

}  // namespace signstream
