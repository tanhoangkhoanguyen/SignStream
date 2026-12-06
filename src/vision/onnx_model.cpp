#include "signstream/vision/onnx_model.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <functional>
#include <numeric>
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

std::size_t elements(const std::vector<int64_t>& shape) {
    return std::accumulate(shape.begin(), shape.end(), std::size_t{1}, std::multiplies{});
}

// A tensor's shape with batch 1. Throws unless static float32 but a dynamic
// batch (docs/MODELS.md), which max_batch > 1 needs.
std::vector<int64_t> item_shape(const Ort::TypeInfo& info, std::size_t max_batch) {
    const auto tensor = info.GetTensorTypeAndShapeInfo();
    std::vector<int64_t> shape = tensor.GetShape();
    const bool dynamic = !shape.empty() && shape[0] == -1;
    if (dynamic) {
        shape[0] = 1;
    }
    if (tensor.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
        std::ranges::any_of(shape, [](int64_t d) { return d <= 0; })) {
        throw std::runtime_error("model tensors must be static float32");
    }
    if (max_batch > 1 && !dynamic) {
        throw std::runtime_error("max_batch > 1 needs a dynamic batch");
    }
    return shape;
}

// The first n items of data as a tensor; data must outlive the binding.
Ort::Value items(std::vector<float>& data, std::vector<int64_t> shape, std::size_t n) {
    shape[0] = static_cast<int64_t>(n);
    const auto cpu = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    return Ort::Value::CreateTensor<float>(cpu, data.data(), elements(shape), shape.data(),
                                           shape.size());
}

}  // namespace

OnnxModel::OnnxModel(const std::filesystem::path& path, int threads, std::size_t max_batch)
    : session_(open_session(path, threads)), outputs_(session_.GetOutputCount()) {
    if (session_.GetInputCount() != 1) {
        throw std::runtime_error("model must have one input");
    }
    if (max_batch == 0) {
        throw std::invalid_argument("max_batch must be at least 1");
    }
    Ort::AllocatorWithDefaultOptions alloc;
    const auto input_name = session_.GetInputNameAllocated(0, alloc);
    const std::vector<int64_t> input_shape = item_shape(session_.GetInputTypeInfo(0), max_batch);
    std::vector<Ort::AllocatedStringPtr> names;
    std::vector<std::vector<int64_t>> shapes;
    input_.resize(max_batch * elements(input_shape));
    for (std::size_t i = 0; i < outputs_.size(); ++i) {
        names.push_back(session_.GetOutputNameAllocated(i, alloc));
        shapes.push_back(item_shape(session_.GetOutputTypeInfo(i), max_batch));
        outputs_[i].resize(max_batch * elements(shapes[i]));
    }
    for (std::size_t n = 1; n <= max_batch; ++n) {
        Ort::IoBinding& binding = bindings_.emplace_back(session_);
        binding.BindInput(input_name.get(), items(input_, input_shape, n));
        for (std::size_t i = 0; i < outputs_.size(); ++i) {
            binding.BindOutput(names[i].get(), items(outputs_[i], shapes[i], n));
        }
    }
}

std::string OnnxModel::metadata(const char* key) const {
    Ort::AllocatorWithDefaultOptions alloc;
    const auto value = session_.GetModelMetadata().LookupCustomMetadataMapAllocated(key, alloc);
    return value ? value.get() : "";
}

void OnnxModel::run(std::size_t n) {
    if (n == 0 || n > bindings_.size()) {
        throw std::out_of_range("batch outside 1..max_batch");
    }
    session_.Run(Ort::RunOptions{nullptr}, bindings_[n - 1]);
    batch_ = n;
}

}  // namespace signstream
