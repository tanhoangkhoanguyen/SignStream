add_executable(core_tests
  io/decoder_test.cpp io/latest_frame_test.cpp io/npy_test.cpp io/shards_test.cpp
  vision/crop_test.cpp vision/dedup_test.cpp vision/hand_tracker_test.cpp
  vision/landmark_detector_test.cpp vision/onnx_model_test.cpp vision/palm_detector_test.cpp
  vision/person_palms_test.cpp vision/person_tracker_test.cpp vision/player_hands_test.cpp
  vision/pose_detector_test.cpp vision/roi_test.cpp vision/slots_test.cpp
  pipeline/activation_test.cpp pipeline/classifier_test.cpp pipeline/combo_test.cpp pipeline/extract_test.cpp pipeline/frame_features_test.cpp pipeline/latency_log_test.cpp
  pipeline/normalize_test.cpp pipeline/player_features_test.cpp pipeline/player_log_test.cpp
  ui/overlay_test.cpp)
target_include_directories(core_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})  # golden.h
target_link_libraries(core_tests PRIVATE signstream_core GTest::gtest_main)
target_compile_definitions(core_tests PRIVATE SIGNSTREAM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
signstream_copy_runtime_dlls(core_tests)  # before discovery, which runs the binary
gtest_discover_tests(core_tests)
