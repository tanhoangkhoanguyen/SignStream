#pragma once

#include <cstddef>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

#include <onnxruntime_cxx_api.h>

namespace signstream {

// An ONNX model with one float32 input and float32 outputs, all of static
// shape but a dynamic batch (docs/MODELS.md). Buffers for max_batch items are
// allocated once and bound to the session for each batch size, so run(n) reads
// input() and writes output(i) in place.
class OnnxModel {
public:
    // Throws std::runtime_error if the loaded onnxruntime DLL is not the
    // version built against, a tensor is not static float32 but its batch, or
    // max_batch > 1 and the batch is static; Ort::Exception if the model cannot
    // be loaded; std::invalid_argument if max_batch is 0. threads: intra-op
    // threads, 0 = ORT's default.
    explicit OnnxModel(const std::filesystem::path& path, int threads = 0,
                       std::size_t max_batch = 1);

    // max_batch items, one after another.
    std::span<float> input() { return input_; }
    // Runs the first n items of input(). Throws std::out_of_range unless
    // 1 <= n <= max_batch.
    void run(std::size_t n = 1);
    std::size_t output_count() const { return outputs_.size(); }
    // The model's custom metadata value for key, "" if it has none.
    std::string metadata(const char* key) const;
    // The last run's n items (1 before any run).
    std::span<const float> output(std::size_t i) const {
        return std::span(outputs_.at(i)).first(outputs_[i].size() / bindings_.size() * batch_);
    }

private:
    Ort::Session session_;
    std::vector<float> input_;
    std::vector<std::vector<float>> outputs_;
    std::vector<Ort::IoBinding> bindings_;  // [n - 1]: the first n items
    std::size_t batch_ = 1;
};

}  // namespace signstream
