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

# Executables of every subfolder land in build/<config>/, next to their DLLs.
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR})

add_subdirectory(src)    # signstream_core library
add_subdirectory(tests)  # core_tests
add_subdirectory(apps)   # extract, track
add_subdirectory(tools)  # hello_cv, hello_ort setup checks
