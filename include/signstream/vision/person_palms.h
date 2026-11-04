#pragma once

#include <cstddef>
#include <filesystem>
#include <span>
#include <vector>

#include <opencv2/core/mat.hpp>

#include "signstream/vision/palm_detector.h"
#include "signstream/vision/pose_detector.h"

namespace signstream {

// The square the palm detector searches for a person's hands (#67): centered
// 0.3 of the way from the shoulder center to the hip center, side 1.6 x the
// upper-body radius (shoulder center to keypoint 3). On three signers side by
// side, it keeps 74% of the hands found on each alone; the whole frame 42%.
RotatedRect hand_crop(const Person& person);

struct PersonPalm {
    std::size_t person;  // index into the people detected in
    Palm palm;           // frame pixels
};

// Drops, in place, each palm that overlaps (IoU > 0.3) a palm of another
// person nearer that person's body axis (line from shoulder center to hip
// center): a hand found in two crops stays with one person. Keeps the order
// otherwise; people are those the palms index.
void drop_shared_palms(std::span<const Person> people, std::vector<PersonPalm>& palms);

// The palm detector on each person's hand_crop, in one batch. A palm belongs
// to the person whose crop it was found in (drop_shared_palms).
class PersonPalmDetector {
public:
    // models_dir holds hand_detector.onnx (dynamic batch, docs/MODELS.md).
    // threads as OnnxModel. Throws as PalmDetector.
    explicit PersonPalmDetector(const std::filesystem::path& models_dir, int threads = 0);

    // Palms of people (at most kMaxPlayers) in a BGR frame, at most 2 per
    // person, best first per person, into out (replaced). Throws
    // std::out_of_range on more than kMaxPlayers people.
    void detect(const cv::Mat& bgr, std::span<const Person> people, std::vector<PersonPalm>& out);

private:
    PalmDetector detector_;
    std::vector<Anchor> anchors_;  // fixed by the model: made once
    std::vector<RotatedRect> crops_;  // per-frame buffers, reused
    std::vector<Palm> palms_;
};

}  // namespace signstream
