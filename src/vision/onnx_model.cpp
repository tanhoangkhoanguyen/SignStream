#include "signstream/vision/onnx_model.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

namespace signstream {
namespace {

Ort::Session open_session(const std::filesystem::path& path, int threads) {
    // Windows ships an older onnxruntime.dll in System32; check before any Ort call.
    const char* loaded = OrtGetApiBase()->GetVersionString();
    if (std::strcmp(loaded, SIGNSTREAM_ORT_VERSION) != 0) {
        throw std::runtime_error(std::string("loaded onnxruntime ") + loaded +
                                 ", built against " SIGNSTREAM_ORT_VERSION);
    }
    static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "signstream");
    Ort::SessionOptions options;
    // No busy-waiting between runs: the waiting threads would take the cores from
    // the other model's session and from decoding (bench/ort.md).
    options.AddConfigEntry("session.intra_op.allow_spinning", "0");
    options.SetIntraOpNumThreads(threads);
    return Ort::Session(env, path.c_str(), options);
}

// A float32 tensor of `shape` over `data`, which must outlive the binding.
Ort::Value bind_buffer(const Ort::TypeInfo& info, std::vector<float>& data) {
    const auto tensor = info.GetTensorTypeAndShapeInfo();
    const std::vector<int64_t> shape = tensor.GetShape();
    if (tensor.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
        std::ranges::any_of(shape, [](int64_t d) { return d <= 0; })) {
        throw std::runtime_error("model tensors must be static float32");
    }
    data.resize(tensor.GetElementCount());
    const auto cpu = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    return Ort::Value::CreateTensor<float>(cpu, data.data(), data.size(), shape.data(), shape.size());
}

}  // namespace

OnnxModel::OnnxModel(const std::filesystem::path& path, int threads)
    : session_(open_session(path, threads)), binding_(session_), outputs_(session_.GetOutputCount()) {
    if (session_.GetInputCount() != 1) {
        throw std::runtime_error("model must have one input");
    }
    Ort::AllocatorWithDefaultOptions alloc;
    binding_.BindInput(session_.GetInputNameAllocated(0, alloc).get(),
                       bind_buffer(session_.GetInputTypeInfo(0), input_));
    for (std::size_t i = 0; i < outputs_.size(); ++i) {
        binding_.BindOutput(session_.GetOutputNameAllocated(i, alloc).get(),
                            bind_buffer(session_.GetOutputTypeInfo(i), outputs_[i]));
    }
}

void OnnxModel::run() { session_.Run(Ort::RunOptions{nullptr}, binding_); }

}  // namespace signstream
