#pragma once

#include <array>
#include <cstddef>
#include <span>
#include <vector>

#include "signstream/vision/crop.h"
#include "signstream/frame.h"
#include "signstream/vision/palm_detector.h"

namespace signstream {

// Angle in [-pi, pi).
float normalize_radians(float angle);

// Rotation that turns the start -> end vector (pixels) to the target angle.
float rotation(float start_x, float start_y, float end_x, float end_y, float target);

// Shift along the rect's own y axis by shift_y * h, then square on the long side
// and scale (RectTransformationCalculator, square_long, pixels).
RotatedRect transform_rect(const RotatedRect& rect, float scale, float shift_y);

// Palm in frame pixels -> hand ROI for the landmark model, rotated so wrist ->
// middle finger MCP points to the target angle (python/signstream/hands/hands_onnx.py, palm_roi).
RotatedRect palm_roi(const Palm& palm);

// xmin, ymin, xmax, ymax of the rect, rotation ignored (rectangle_util.cc ToRectangle).
std::array<float, 4> bounds_box(const RotatedRect& r);

// Hand association, palms first (docs/FORMAT.md): with the new palms' ROIs in
// rois[first, end), appends each tracked ROI that overlaps none of them by
// IoU > max_iou (bounds).
void add_tracked(std::vector<RotatedRect>& rois, std::size_t first,
                 std::span<const RotatedRect> tracked, float max_iou);

// Hand landmarks (x, y, z per landmark) in frame pixels -> ROI for the next
// frame in VIDEO mode (python/signstream/hands/hands_onnx.py, landmarks_roi).
RotatedRect landmarks_roi(const std::array<float, kLandmarks * 3>& points);

}  // namespace signstream
