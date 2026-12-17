# Optional native dispatcher bindings for torchcodec. The core remains the
# user's installed pinned package; no Python extension is loaded.
set(QVAC_GRID_TORCHCODEC_CORE_LIBRARY "" CACHE FILEPATH
  "Installed torchcodec 0.17.0 core library for the selected FFmpeg ABI")
set(QVAC_GRID_FFMPEG_ROOT "" CACHE PATH "FFmpeg prefix for native video bindings")
if(NOT QVAC_GRID_TORCHCODEC_CORE_LIBRARY)
  return()
endif()
if(NOT EXISTS "${QVAC_GRID_TORCHCODEC_CORE_LIBRARY}")
  message(FATAL_ERROR "Missing QVAC_GRID_TORCHCODEC_CORE_LIBRARY")
endif()
qvac_grid_fetch_release(torchcodec "v0.17.0"
  "095b45702643875516d79c20005bdd05fb998368b4e4cd63e97e01e133c8a34d"
  "https://github.com/pytorch/torchcodec/archive/refs/tags/v0.17.0.tar.gz")
qvac_grid_apply_patches(torchcodec "${torchcodec_SOURCE_DIR}")
find_path(QVAC_GRID_FFMPEG_INCLUDE_DIR libavutil/pixdesc.h
  HINTS "${QVAC_GRID_FFMPEG_ROOT}/include" REQUIRED)
set(qvac_grid_video_libraries)
foreach(component avutil avcodec avformat avdevice avfilter swscale swresample)
  find_library(QVAC_GRID_FFMPEG_${component}_LIBRARY ${component}
    HINTS "${QVAC_GRID_FFMPEG_ROOT}" PATH_SUFFIXES lib lib64
    "lib/${CMAKE_LIBRARY_ARCHITECTURE}" REQUIRED)
  list(APPEND qvac_grid_video_libraries "${QVAC_GRID_FFMPEG_${component}_LIBRARY}")
endforeach()
add_library(qvac_grid_torchcodec_ops SHARED
  "${torchcodec_SOURCE_DIR}/src/torchcodec/_core/custom_ops.cpp")
target_include_directories(qvac_grid_torchcodec_ops PRIVATE
  "${torchcodec_SOURCE_DIR}/src/torchcodec/_core"
  "${QVAC_GRID_FFMPEG_INCLUDE_DIR}" ${TORCH_INCLUDE_DIRS})
target_compile_definitions(qvac_grid_torchcodec_ops PRIVATE
  FMT_HEADER_ONLY TORCH_TARGET_VERSION=0x020b000000000000)
target_compile_options(qvac_grid_torchcodec_ops PRIVATE -O3 ${QVAC_GRID_IMAGE_PROCESSOR_CXX_FLAGS})
target_link_libraries(qvac_grid_torchcodec_ops PRIVATE
  "${QVAC_GRID_TORCHCODEC_CORE_LIBRARY}" ${TORCH_LIBRARIES} ${qvac_grid_video_libraries})
install(TARGETS qvac_grid_torchcodec_ops LIBRARY DESTINATION lib/qvac-grid)
