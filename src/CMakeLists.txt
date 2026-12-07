# Shared by the extractor and the realtime app (see docs/FORMAT.md).
add_library(signstream_core
  io/decoder.cpp io/latest_frame.cpp io/npy.cpp io/prefetch_decoder.cpp io/shards.cpp
  vision/crop.cpp vision/dedup.cpp vision/hand_tracker.cpp vision/landmark_detector.cpp
  vision/onnx_model.cpp vision/palm_detector.cpp vision/person_palms.cpp vision/person_tracker.cpp
  vision/player_hands.cpp vision/pose_detector.cpp vision/roi.cpp vision/slots.cpp
  pipeline/activation.cpp pipeline/classifier.cpp pipeline/combo.cpp pipeline/extract.cpp pipeline/frame_features.cpp pipeline/latency_log.cpp pipeline/normalize.cpp
  pipeline/player_features.cpp pipeline/player_log.cpp
  ui/overlay.cpp)
target_include_directories(signstream_core PUBLIC ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(signstream_core PUBLIC ${OpenCV_LIBS} onnxruntime::onnxruntime)
