#pragma once

#include <vector>

#include "signstream/vision/slots.h"

namespace signstream {

// Two hands (landmarks in frame pixels) are one: at least 10 of 21 landmarks
// closer than 0.2 x the larger baseline (longest side of wrist / index MCP /
// pinky MCP), and landmark bounds overlapping by IoU > 0.2
// (hand_landmarks_deduplication_calculator.cc; python/signstream/hands/hands_onnx.py, same_hand).
bool same_hand(const DetectedHand& a, const DetectedHand& b);

// Drops, in place, each hand that is the same hand as an earlier kept one.
void deduplicate(std::vector<DetectedHand>& hands);

}  // namespace signstream
