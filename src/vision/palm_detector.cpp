#include "signstream/vision/palm_detector.h"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <stdexcept>

#include <opencv2/core.hpp>

namespace signstream {

std::vector<Anchor> ssd_anchors(int size, std::span<const int> strides) {
    // SsdAnchorsCalculator: 2 anchors per cell and layer (aspect ratio 1 +
    // interpolated scale). Consecutive layers with the same stride share a grid.
    std::vector<Anchor> out;
    for (std::size_t first = 0, last = 0; first < strides.size(); first = last) {
        while (last < strides.size() && strides[last] == strides[first]) {
            ++last;
        }
        const int n = (size + strides[first] - 1) / strides[first];
        const auto per_cell = 2 * (last - first);
        for (int y = 0; y < n; ++y) {
            for (int x = 0; x < n; ++x) {
                out.insert(out.end(), per_cell, {(x + 0.5f) / n, (y + 0.5f) / n});
            }
        }
    }
    return out;
}

std::vector<Anchor> ssd_anchors() {
    // hand_detector_graph.cc: 24x24 x 2, then 12x12 x 6 anchors.
    constexpr int kStrides[] = {8, 16, 16, 16};
    return ssd_anchors(kDetectorSize, kStrides);
}

template <int K>
void decode_detections(std::span<const float> raw_boxes, std::span<const float> raw_scores,
                       std::span<const Anchor> anchors, const RotatedRect& rect, float scale,
                       float min_score, std::vector<Detection<K>>& out) {
    // TensorsToDetectionsCalculator options, the same in hand_detector_graph.cc
    // and pose_detector_graph.cc.
    constexpr double kScoreClip = 100;       // logits clipped before the sigmoid
    constexpr std::size_t kRow = 4 + 2 * K;  // box x, y, w, h, keypoints
    if (raw_scores.size() != anchors.size() || raw_boxes.size() != anchors.size() * kRow) {
        throw std::invalid_argument("detector outputs do not match the anchors");
    }
    // [0, 1] of the detector input -> frame pixels; the letterbox is not rotated.
    const auto to_x = [&](float v) { return rect.cx + (v - 0.5f) * rect.w; };
    const auto to_y = [&](float v) { return rect.cy + (v - 0.5f) * rect.h; };
    out.clear();
    for (std::size_t i = 0; i < anchors.size(); ++i) {
        const float* raw = raw_boxes.data() + i * kRow;
        // double: exp(100) overflows float.
        const double logit = std::clamp<double>(raw_scores[i], -kScoreClip, kScoreClip);
        const double score = 1 / (1 + std::exp(-logit));
        if (score < min_score || raw[2] < 0 || raw[3] < 0) {
            continue;
        }
        const Anchor a = anchors[i];
        const float cx = raw[0] / scale + a.x, cy = raw[1] / scale + a.y;  // anchor size 1
        const float half_w = raw[2] / scale / 2, half_h = raw[3] / scale / 2;
        Detection<K>& det = out.emplace_back();
        det.box = {to_x(cx - half_w), to_y(cy - half_h), to_x(cx + half_w), to_y(cy + half_h)};
        for (std::size_t k = 0; k < det.keypoints.size(); k += 2) {
            det.keypoints[k] = to_x(raw[4 + k] / scale + a.x);
            det.keypoints[k + 1] = to_y(raw[5 + k] / scale + a.y);
        }
        det.score = static_cast<float>(score);
    }
}

template void decode_detections(std::span<const float>, std::span<const float>,
                                std::span<const Anchor>, const RotatedRect&, float, float,
                                std::vector<Palm>&);
template void decode_detections(std::span<const float>, std::span<const float>,
                                std::span<const Anchor>, const RotatedRect&, float, float,
                                std::vector<Detection<4>>&);  // pose_detector.h's Person

float iou(const std::array<float, 4>& a, const std::array<float, 4>& b) {
    const float w = std::max(0.0f, std::min(a[2], b[2]) - std::max(a[0], b[0]));
    const float h = std::max(0.0f, std::min(a[3], b[3]) - std::max(a[1], b[1]));
    const float inter = w * h;
    const float area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
    return area > 0 ? inter / area : 0;
}

namespace {

template <std::size_t N>
void add_weighted(std::array<double, N>& sum, const std::array<float, N>& v, double w) {
    for (std::size_t j = 0; j < N; ++j) {
        sum[j] += w * v[j];
    }
}

template <std::size_t N>
void set_mean(std::array<float, N>& out, const std::array<double, N>& sum, double total) {
    for (std::size_t j = 0; j < N; ++j) {
        out[j] = static_cast<float>(sum[j] / total);
    }
}

}  // namespace

template <int K>
void weighted_nms(std::vector<Detection<K>>& dets, std::size_t max_out, float max_iou) {
    std::ranges::stable_sort(dets, std::ranges::greater{}, &Detection<K>::score);
    // [begin, first): outputs; [first, last): detections not merged yet, by score.
    auto first = dets.begin(), last = dets.end();
    while (first != last && static_cast<std::size_t>(first - dets.begin()) < max_out) {
        const Detection<K> best = *first++;
        // A zero-area best merges nothing, not even itself: MediaPipe keeps it and stops.
        if (iou(best.box, best.box) <= max_iou) {
            last = first;
            break;
        }
        double total = 0;
        std::array<double, 4> box{};
        std::array<double, 2 * K> keypoints{};
        auto keep = first;
        for (auto it = std::prev(first); it != last; ++it) {  // best itself, then the rest
            const Detection<K> det = *it;
            if (iou(best.box, det.box) <= max_iou) {
                *keep++ = det;
                continue;
            }
            total += det.score;
            add_weighted(box, det.box, det.score);
            add_weighted(keypoints, det.keypoints, det.score);
        }
        Detection<K>& merged = *std::prev(first);  // best's slot; keeps its score
        set_mean(merged.box, box, total);
        set_mean(merged.keypoints, keypoints, total);
        last = keep;
    }
    dets.erase(first, dets.end());
}

template void weighted_nms(std::vector<Palm>&, std::size_t, float);
template void weighted_nms(std::vector<Detection<4>>&, std::size_t, float);

namespace {

constexpr std::size_t kInput = kDetectorSize * kDetectorSize * 3;

}  // namespace

PalmDetector::PalmDetector(const std::filesystem::path& model, int threads, std::size_t max_batch)
    : model_(model, threads, max_batch) {
    if (model_.input().size() != max_batch * kInput || model_.output_count() != 2) {
        throw std::runtime_error("not the palm detector: " + model.string());
    }
}

RotatedRect PalmDetector::run(const cv::Mat& bgr) {
    const RotatedRect rect = letterbox(bgr.cols, bgr.rows);
    crop(bgr, rect, kDetectorSize, cv::BORDER_CONSTANT, model_.input());
    model_.run();
    return rect;
}

void PalmDetector::run(const cv::Mat& bgr, std::span<const RotatedRect> crops) {
    const std::span<float> input = model_.input();
    if (crops.size() * kInput > input.size()) {
        throw std::out_of_range("more crops than max_batch");
    }
    for (std::size_t k = 0; k < crops.size(); ++k) {
        crop(bgr, crops[k], kDetectorSize, cv::BORDER_CONSTANT, input.subspan(k * kInput, kInput));
    }
    model_.run(crops.size());
}

}  // namespace signstream
