#pragma once

#include <cstddef>
#include <filesystem>
#include <span>
#include <vector>

#include <onnxruntime_cxx_api.h>

namespace signstream {

// An ONNX model with one float32 input and float32 outputs, all of static
// shape but a dynamic batch, bound as 1 (docs/MODELS.md). The buffers are allocated once and bound to the
// session, so run() reads input() and writes output(i) in place.
class OnnxModel {
public:
    // Throws std::runtime_error if the loaded onnxruntime DLL is not the
    // version built against, or a tensor is not static float32; Ort::Exception
    // if the model cannot be loaded. threads: intra-op threads, 0 = ORT's default.
    explicit OnnxModel(const std::filesystem::path& path, int threads = 0);

    std::span<float> input() { return input_; }
    void run();
    std::size_t output_count() const { return outputs_.size(); }
    std::span<const float> output(std::size_t i) const { return outputs_.at(i); }

private:
    Ort::Session session_;
    Ort::IoBinding binding_;
    std::vector<float> input_;
    std::vector<std::vector<float>> outputs_;
};

}  // namespace signstream
