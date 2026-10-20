#pragma once

// Inputs shared by the tests that check C++ steps against python/tests/golden.

#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include "core/npy.h"

namespace signstream {

inline const std::filesystem::path kModels = std::filesystem::path(SIGNSTREAM_SOURCE_DIR) / "models";

inline NpyArray golden(const std::string& name) {
    std::ifstream in(std::string(SIGNSTREAM_SOURCE_DIR "/python/tests/golden/") + name,
                     std::ios::binary);
    return read_npy(in);
}

// make_golden.py's 20 frames: per test photo, sorted, its flips, quarter turns
// and halves. Empty if a photo is missing (run python/get_models.py).
inline std::vector<cv::Mat> golden_frames() {
    std::vector<cv::Mat> out;
    for (const char* name : {"left_hands.jpg", "right_hands.jpg"}) {
        const cv::Mat image = cv::imread((kModels / name).string());
        if (image.empty()) {
            return {};
        }
        const int w = image.cols, h = image.rows;
        out.push_back(image);
        for (const int flip : {1, 0}) {
            cv::flip(image, out.emplace_back(), flip);
        }
        for (const int turn : {cv::ROTATE_90_CLOCKWISE, cv::ROTATE_180, cv::ROTATE_90_COUNTERCLOCKWISE}) {
            cv::rotate(image, out.emplace_back(), turn);
        }
        for (const cv::Rect half : {cv::Rect(0, 0, w / 2, h), cv::Rect(w / 2, 0, w - w / 2, h),
                                    cv::Rect(0, 0, w, h / 2), cv::Rect(0, h / 2, w, h - h / 2)}) {
            out.push_back(image(half));
        }
    }
    return out;
}

}  // namespace signstream
