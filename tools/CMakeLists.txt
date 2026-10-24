# Setup checks: OpenCV decodes video and the camera, ONNX Runtime runs a model.
add_executable(hello_cv hello_cv.cpp)
target_link_libraries(hello_cv PRIVATE ${OpenCV_LIBS})

add_executable(hello_ort hello_ort.cpp)
target_link_libraries(hello_ort PRIVATE onnxruntime::onnxruntime)
signstream_copy_runtime_dlls(hello_ort)
