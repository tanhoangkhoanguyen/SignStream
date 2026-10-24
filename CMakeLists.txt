cmake_minimum_required(VERSION 3.25)
project(SignStream LANGUAGES CXX)

# Without the vcpkg toolchain, find_package picks up a random system OpenCV
# (or fails with a confusing message). Fail early instead.
if(NOT DEFINED VCPKG_TOOLCHAIN)
  message(FATAL_ERROR "Configure with a preset (cmake --preset default) and set VCPKG_ROOT.")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(MSVC)
  add_compile_options(/W4 /permissive- /utf-8)
endif()

find_package(OpenCV REQUIRED COMPONENTS core imgproc videoio highgui)
message(STATUS "OpenCV ${OpenCV_VERSION}")

include(cmake/OnnxRuntime.cmake)
message(STATUS "ONNX Runtime ${ORT_VERSION}")

find_package(GTest CONFIG REQUIRED)
include(GoogleTest)
enable_testing()

# Shared by the extractor and the realtime app (see docs/FORMAT.md).
add_library(signstream_core
  core/crop.cpp core/decoder.cpp core/dedup.cpp core/extract.cpp core/hand_tracker.cpp
  core/landmark_detector.cpp core/normalize.cpp core/npy.cpp core/onnx_model.cpp
  core/palm_detector.cpp core/prefetch_decoder.cpp core/roi.cpp core/shards.cpp core/slots.cpp)
target_include_directories(signstream_core PUBLIC ${CMAKE_SOURCE_DIR})
target_link_libraries(signstream_core PUBLIC ${OpenCV_LIBS} onnxruntime::onnxruntime)

add_executable(core_tests
  core/tests/crop_test.cpp core/tests/decoder_test.cpp core/tests/dedup_test.cpp
  core/tests/extract_test.cpp core/tests/hand_tracker_test.cpp
  core/tests/landmark_detector_test.cpp core/tests/normalize_test.cpp core/tests/npy_test.cpp
  core/tests/onnx_model_test.cpp core/tests/palm_detector_test.cpp core/tests/roi_test.cpp
  core/tests/shards_test.cpp core/tests/slots_test.cpp)
target_link_libraries(core_tests PRIVATE signstream_core GTest::gtest_main)
target_compile_definitions(core_tests PRIVATE SIGNSTREAM_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
signstream_copy_runtime_dlls(core_tests)  # before discovery, which runs the binary
gtest_discover_tests(core_tests)

add_executable(hello_cv apps/hello_cv.cpp)
target_link_libraries(hello_cv PRIVATE ${OpenCV_LIBS})

add_executable(hello_ort apps/hello_ort.cpp)
target_link_libraries(hello_ort PRIVATE onnxruntime::onnxruntime)
signstream_copy_runtime_dlls(hello_ort)

add_executable(extract apps/extract.cpp)
target_link_libraries(extract PRIVATE signstream_core)
target_compile_definitions(extract PRIVATE SIGNSTREAM_SOURCE_DIR="${CMAKE_SOURCE_DIR}")  # data/, models/
signstream_copy_runtime_dlls(extract)

add_executable(track apps/track.cpp)
target_link_libraries(track PRIVATE signstream_core)
target_compile_definitions(track PRIVATE SIGNSTREAM_SOURCE_DIR="${CMAKE_SOURCE_DIR}")  # models/
signstream_copy_runtime_dlls(track)
