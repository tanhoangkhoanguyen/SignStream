#pragma once

#include "core/crop.h"
#include "core/palm_detector.h"

namespace signstream {

// Angle in [-pi, pi).
float normalize_radians(float angle);

// Rotation that turns the start -> end vector (pixels) to the target angle.
float rotation(float start_x, float start_y, float end_x, float end_y, float target);

// Shift along the rect's own y axis by shift_y * h, then square on the long side
// and scale (RectTransformationCalculator, square_long, pixels).
RotatedRect transform_rect(const RotatedRect& rect, float scale, float shift_y);

// Palm in frame pixels -> hand ROI for the landmark model, rotated so wrist ->
// middle finger MCP points to the target angle (python/hands_onnx.py, palm_roi).
RotatedRect palm_roi(const Palm& palm);

}  // namespace signstream
