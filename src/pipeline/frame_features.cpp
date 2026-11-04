#include "signstream/pipeline/frame_features.h"

#include "signstream/vision/slots.h"

namespace signstream {

FrameFeatures::FrameFeatures(const std::filesystem::path& models_dir) : tracker_(models_dir) {}

std::size_t FrameFeatures::run(const cv::Mat& bgr, std::span<float, kFeatures> out, StageTimes* times) {
    tracker_.track(bgr, hands_, times);
    assign_slots(hands_, raw_);
    normalize(raw_, out);
    return hands_.size();
}

}  // namespace signstream
