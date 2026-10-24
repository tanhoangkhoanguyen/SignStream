#include "signstream/vision/onnx_model.h"

#include <gtest/gtest.h>

#include <filesystem>
#include <string>
#include <vector>

namespace signstream {
namespace {

namespace fs = std::filesystem;

fs::path model_path(const std::string& name) {
    return fs::path(SIGNSTREAM_SOURCE_DIR) / "models" / (name + ".onnx");
}

#define SKIP_WITHOUT(name)                                                       \
    if (!fs::is_regular_file(model_path(name))) {                                \
        GTEST_SKIP() << "run signstream.hands.get_models and convert_models (README)"; \
    }

std::vector<std::size_t> sizes(const OnnxModel& model) {
    std::vector<std::size_t> out;
    for (std::size_t i = 0; i < model.output_count(); ++i) {
        out.push_back(model.output(i).size());
    }
    return out;
}

void fill_ramp(std::span<float> x) {
    for (std::size_t i = 0; i < x.size(); ++i) {
        x[i] = static_cast<float>(i % 256) / 255.0f;
    }
}

// docs/MODELS.md: input_1 NHWC, outputs in the model's order.
TEST(OnnxModel, BindsTheDetectorBuffers) {
    SKIP_WITHOUT("hand_detector");
    OnnxModel model(model_path("hand_detector"));
    EXPECT_EQ(model.input().size(), 192u * 192 * 3);
    EXPECT_EQ(sizes(model), (std::vector<std::size_t>{2016 * 18, 2016}));
}

TEST(OnnxModel, BindsTheLandmarkBuffers) {
    SKIP_WITHOUT("hand_landmarks_detector");
    OnnxModel model(model_path("hand_landmarks_detector"));
    EXPECT_EQ(model.input().size(), 224u * 224 * 3);
    EXPECT_EQ(sizes(model), (std::vector<std::size_t>{63, 1, 1, 63}));
}

// The bound run gives what a plain Session::Run gives on the same input, and
// reads the input buffer as it is at each run.
TEST(OnnxModel, RunMatchesPlainSessionRun) {
    SKIP_WITHOUT("hand_landmarks_detector");
    OnnxModel model(model_path("hand_landmarks_detector"));
    model.run();  // zeros
    const std::vector<float> zeros_out(model.output(0).begin(), model.output(0).end());
    fill_ramp(model.input());
    model.run();

    Ort::Env env;
    Ort::Session session(env, model_path("hand_landmarks_detector").c_str(), Ort::SessionOptions());
    std::vector<float> x(model.input().begin(), model.input().end());
    const int64_t shape[] = {1, 224, 224, 3};
    const auto cpu = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value in = Ort::Value::CreateTensor<float>(cpu, x.data(), x.size(), shape, 4);
    const char* in_names[] = {"input_1"};
    const char* out_names[] = {"Identity", "Identity_1", "Identity_2", "Identity_3"};
    auto expected = session.Run(Ort::RunOptions{nullptr}, in_names, &in, 1, out_names, 4);

    bool changed = false;
    for (std::size_t o = 0; o < 4; ++o) {
        const float* e = expected[o].GetTensorData<float>();
        for (std::size_t i = 0; i < model.output(o).size(); ++i) {
            ASSERT_EQ(model.output(o)[i], e[i]) << "output " << o << " i " << i;
        }
    }
    for (std::size_t i = 0; i < zeros_out.size(); ++i) {
        changed |= zeros_out[i] != model.output(0)[i];
    }
    EXPECT_TRUE(changed);
}

TEST(OnnxModel, MissingModelThrows) {
    EXPECT_THROW(OnnxModel(model_path("missing")), Ort::Exception);
}

}  // namespace
}  // namespace signstream
