add_executable(extract extract.cpp)
target_link_libraries(extract PRIVATE signstream_core)
target_compile_definitions(extract PRIVATE SIGNSTREAM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")  # data/, models/
signstream_copy_runtime_dlls(extract)

add_executable(track track.cpp)
target_link_libraries(track PRIVATE signstream_core)
target_compile_definitions(track PRIVATE SIGNSTREAM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")  # models/
signstream_copy_runtime_dlls(track)

add_executable(realtime realtime.cpp)
target_link_libraries(realtime PRIVATE signstream_core)
target_compile_definitions(realtime PRIVATE SIGNSTREAM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")  # models/
signstream_copy_runtime_dlls(realtime)
