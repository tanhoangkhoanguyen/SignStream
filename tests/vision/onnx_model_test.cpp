#include "signstream/vision/onnx_model.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "signstream/labels.h"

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

// Batch n: each item's outputs are those of a run of that item alone
// (docs/MODELS.md). The palm detector: its Reshapes carry the batch.
TEST(OnnxModel, BatchedRunMatchesSingleRuns) {
    SKIP_WITHOUT("hand_detector");
    OnnxModel batched(model_path("hand_detector"), 0, 3), single(model_path("hand_detector"));
    const std::size_t item = single.input().size();
    ASSERT_EQ(batched.input().size(), 3 * item);
    std::mt19937 rng(0);
    std::uniform_real_distribution<float> uniform(0, 1);
    for (float& v : batched.input()) {
        v = uniform(rng);
    }
    for (const std::size_t n : {3, 2}) {
        batched.run(n);
        for (std::size_t k = 0; k < n; ++k) {
            std::ranges::copy(batched.input().subspan(k * item, item), single.input().begin());
            single.run();
            for (std::size_t o = 0; o < single.output_count(); ++o) {
                const std::span<const float> want = single.output(o);
                ASSERT_EQ(batched.output(o).size(), n * want.size());
                const auto got = batched.output(o).subspan(k * want.size(), want.size());
                EXPECT_TRUE(std::ranges::equal(got, want))
                    << "batch " << n << ", item " << k << ", output " << o;
            }
        }
    }
    EXPECT_THROW(batched.run(0), std::out_of_range);
    EXPECT_THROW(batched.run(4), std::out_of_range);
}

TEST(OnnxModel, StaticBatchRejectsMaxBatch) {
    SKIP_WITHOUT("pose_detector");
    EXPECT_THROW(OnnxModel(model_path("pose_detector"), 0, 2), std::runtime_error);
}

// The classifier stores its label list (signstream.train.export); other models
// have no "labels".
TEST(OnnxModel, ReadsMetadata) {
    if (!fs::is_regular_file(model_path("classifier"))) {
        GTEST_SKIP() << "run signstream.train.export (README)";
    }
    SKIP_WITHOUT("hand_detector");
    std::string labels;
    for (const std::string_view label : kLabels) {
        labels.append(labels.empty() ? "" : ",").append(label);
    }
    EXPECT_EQ(OnnxModel(model_path("classifier")).metadata("labels"), labels);
    EXPECT_EQ(OnnxModel(model_path("hand_detector")).metadata("labels"), "");
}

TEST(OnnxModel, MissingModelThrows) {
    EXPECT_THROW(OnnxModel(model_path("missing")), Ort::Exception);
}

}  // namespace
}  // namespace signstream
