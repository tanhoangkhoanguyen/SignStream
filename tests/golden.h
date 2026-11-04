#pragma once

// Inputs shared by the tests that check C++ steps against python/tests/golden.

#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include "signstream/io/npy.h"

namespace signstream {

inline const std::filesystem::path kModels = std::filesystem::path(SIGNSTREAM_SOURCE_DIR) / "models";

inline NpyArray golden(const std::string& name) {
    std::ifstream in(std::string(SIGNSTREAM_SOURCE_DIR "/python/tests/golden/") + name,
                     std::ios::binary);
    return read_npy(in);
}

// The test photos, sorted as make_golden.py. Empty if one is missing (run
// python/signstream/hands/get_models.py).
inline std::vector<cv::Mat> golden_photos() {
    std::vector<cv::Mat> out;
    for (const char* name : {"left_hands.jpg", "right_hands.jpg"}) {
        out.push_back(cv::imread((kModels / name).string()));
        if (out.back().empty()) {
            return {};
        }
    }
    return out;
}

// make_golden.py's take(): the photo moving by whole pixels, 2 black frames,
// moving again, its left half black, then whole twice.
inline std::vector<cv::Mat> golden_take(const cv::Mat& image) {
    const auto shifted = [&](int dx, int dy) {
        cv::Mat out = cv::Mat::zeros(image.size(), image.type());
        const cv::Size size(image.cols - dx, image.rows - dy);
        image(cv::Rect({0, 0}, size)).copyTo(out(cv::Rect({dx, dy}, size)));
        return out;
    };
    std::vector<cv::Mat> out;
    for (int k = 0; k < 6; ++k) {
        out.push_back(shifted(3 * k, 2 * k));
    }
    for (int k = 0; k < 2; ++k) {
        out.push_back(cv::Mat::zeros(image.size(), image.type()));
    }
    for (int k = 0; k < 4; ++k) {
        out.push_back(shifted(2 * k, k));
    }
    cv::Mat half = image.clone();
    half.colRange(0, image.cols / 2).setTo(0);
    out.insert(out.end(), {half, image, image});
    return out;
}

// make_golden.py's transforms(): the image, its flips, quarter turns and halves.
inline void golden_transforms(const cv::Mat& image, std::vector<cv::Mat>& out) {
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

// make_golden.py's 20 frames: the transforms of each test photo. Empty if a
// photo is missing.
inline std::vector<cv::Mat> golden_frames() {
    std::vector<cv::Mat> out;
    for (const cv::Mat& image : golden_photos()) {
        golden_transforms(image, out);
    }
    return out;
}

}  // namespace signstream
