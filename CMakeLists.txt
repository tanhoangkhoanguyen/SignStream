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

add_executable(hello_cv apps/hello_cv.cpp)
target_link_libraries(hello_cv PRIVATE ${OpenCV_LIBS})

add_executable(hello_ort apps/hello_ort.cpp)
target_link_libraries(hello_ort PRIVATE onnxruntime::onnxruntime)
signstream_copy_runtime_dlls(hello_ort)
