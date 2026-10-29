#pragma once

#include <filesystem>
#include <vector>

#include <opencv2/core/mat.hpp>

#include "signstream/vision/onnx_model.h"
#include "signstream/vision/palm_detector.h"

namespace signstream {

inline constexpr int kPoseSize = 224;  // input side (docs/MODELS.md)

// Keypoints: 0 hip center, 1 full-body size and rotation, 2 shoulder center,
// 3 upper-body size and rotation. box is the face.
using Person = Detection<4>;

// MediaPipe's pose detector (the pose landmarker's person detector) on whole
// frames (python/signstream/hands/pose_onnx.py).
class PoseDetector {
public:
    // threads as OnnxModel. Throws as OnnxModel, or std::runtime_error if the
    // model's input is not 224x224x3.
    explicit PoseDetector(const std::filesystem::path& model, int threads = 0);

    // People in a BGR frame, best score first, frame pixels. Replaces out's contents.
    void detect(const cv::Mat& bgr, std::vector<Person>& out);

private:
    OnnxModel model_;
    std::vector<Anchor> anchors_;
};

}  // namespace signstream
