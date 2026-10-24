// Smoke test for the ONNX Runtime build: one CPU inference on a model with a
// single static-shape float32 input.
//
//   hello_ort <model.onnx> <input.bin> <output.bin>
//
// input.bin / output.bin are raw float32 (native endianness), so results can
// be compared bit-for-bit with Python (see python/tests/test_hello_ort.py).

// Initialise the C++ API after the version check below, not during static
// init: with a mismatched DLL the requested API version would be null.
#define ORT_API_MANUAL_INIT
#include <onnxruntime_cxx_api.h>
#undef ORT_API_MANUAL_INIT

#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <vector>

namespace {

bool read_floats(const std::filesystem::path& path, std::vector<float>& out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        return false;
    }
    const auto bytes = static_cast<std::size_t>(f.tellg());
    if (bytes % sizeof(float) != 0) {
        return false;
    }
    out.resize(bytes / sizeof(float));
    f.seekg(0);
    return static_cast<bool>(f.read(reinterpret_cast<char*>(out.data()), bytes));
}

bool write_floats(const std::filesystem::path& path, const float* data, std::size_t n) {
    std::ofstream f(path, std::ios::binary);
    return static_cast<bool>(
        f.write(reinterpret_cast<const char*>(data), n * sizeof(float)));
}

int run(const std::filesystem::path& model_path, const std::filesystem::path& in_path,
        const std::filesystem::path& out_path) {
    // Windows ships an older onnxruntime.dll in System32; fail loudly if the
    // loader picked it instead of the copy next to this binary.
    const char* runtime_version = OrtGetApiBase()->GetVersionString();
    if (std::strcmp(runtime_version, SIGNSTREAM_ORT_VERSION) != 0) {
        std::fprintf(stderr, "error: loaded onnxruntime %s, built against %s\n",
                     runtime_version, SIGNSTREAM_ORT_VERSION);
        return 1;
    }
    Ort::InitApi();
    std::printf("onnxruntime %s\n", runtime_version);

    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "hello_ort");
    Ort::SessionOptions opts;
    opts.SetIntraOpNumThreads(1);  // deterministic and easy to compare
    Ort::Session session(env, model_path.c_str(), opts);

    if (session.GetInputCount() != 1 || session.GetOutputCount() < 1) {
        std::fprintf(stderr, "error: expected exactly 1 input\n");
        return 1;
    }

    Ort::AllocatorWithDefaultOptions alloc;
    const auto in_name = session.GetInputNameAllocated(0, alloc);
    const auto out_name = session.GetOutputNameAllocated(0, alloc);
    const auto in_info = session.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo();
    if (in_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        std::fprintf(stderr, "error: input must be float32\n");
        return 1;
    }
    const std::vector<int64_t> shape = in_info.GetShape();
    for (const int64_t d : shape) {
        if (d <= 0) {
            std::fprintf(stderr, "error: input shape must be static\n");
            return 1;
        }
    }
    const auto expected = static_cast<std::size_t>(in_info.GetElementCount());

    std::vector<float> input;
    if (!read_floats(in_path, input)) {
        std::fprintf(stderr, "error: cannot read float32 data from input file\n");
        return 1;
    }
    if (input.size() != expected) {
        std::fprintf(stderr, "error: input has %zu floats, model expects %zu\n",
                     input.size(), expected);
        return 1;
    }

    const auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value in_tensor = Ort::Value::CreateTensor<float>(
        mem, input.data(), input.size(), shape.data(), shape.size());

    const char* in_names[] = {in_name.get()};
    const char* out_names[] = {out_name.get()};
    auto outputs = session.Run(Ort::RunOptions{nullptr}, in_names, &in_tensor, 1,
                               out_names, 1);

    const auto out_info = outputs[0].GetTensorTypeAndShapeInfo();
    if (out_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        std::fprintf(stderr, "error: output must be float32\n");
        return 1;
    }
    const float* out = outputs[0].GetTensorData<float>();
    const auto n = out_info.GetElementCount();

    std::printf("input  %s: %zu floats\n", in_name.get(), input.size());
    std::printf("output %s:", out_name.get());
    for (std::size_t i = 0; i < n; ++i) {
        std::printf(" %.6f", out[i]);
    }
    std::printf("\n");

    if (!write_floats(out_path, out, n)) {
        std::fprintf(stderr, "error: cannot write output file\n");
        return 1;
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 4) {
        std::fprintf(stderr, "usage: hello_ort <model.onnx> <input.bin> <output.bin>\n");
        return 2;
    }
    try {
        return run(argv[1], argv[2], argv[3]);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
