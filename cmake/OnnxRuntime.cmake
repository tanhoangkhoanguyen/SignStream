# ONNX Runtime prebuilt release (CPU build, see bench/HARDWARE.md).
# Downloaded at configure time; the hash pins the exact archive.

if(NOT WIN32)
  message(FATAL_ERROR "Only the Windows x64 ONNX Runtime archive is pinned.")
endif()

set(ORT_VERSION 1.31.0)

include(FetchContent)
FetchContent_Declare(onnxruntime
  URL https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/onnxruntime-win-x64-${ORT_VERSION}.zip
  URL_HASH SHA256=3958d8a44984160692c1b4ffd0de3cb48f8c39f9d34bb31e433db06e30b82195
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
FetchContent_MakeAvailable(onnxruntime)

add_library(onnxruntime::onnxruntime SHARED IMPORTED)
set_target_properties(onnxruntime::onnxruntime PROPERTIES
  IMPORTED_LOCATION "${onnxruntime_SOURCE_DIR}/lib/onnxruntime.dll"
  IMPORTED_IMPLIB "${onnxruntime_SOURCE_DIR}/lib/onnxruntime.lib"
  INTERFACE_INCLUDE_DIRECTORIES "${onnxruntime_SOURCE_DIR}/include"
  # The C++ API headers fail to compile below C++17.
  INTERFACE_COMPILE_FEATURES cxx_std_17
  # Lets binaries check that the DLL loaded at runtime is the one we built
  # against: Windows ships an older onnxruntime.dll in System32.
  INTERFACE_COMPILE_DEFINITIONS "SIGNSTREAM_ORT_VERSION=\"${ORT_VERSION}\""
)

# Copy imported DLLs (e.g. onnxruntime.dll) next to the target so the loader
# never falls back to System32.
function(signstream_copy_runtime_dlls target)
  add_custom_command(TARGET ${target} POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            $<TARGET_RUNTIME_DLLS:${target}> $<TARGET_FILE_DIR:${target}>
    COMMAND_EXPAND_LISTS
  )
endfunction()
