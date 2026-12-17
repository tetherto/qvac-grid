#pragma once
#include "qvac_grid/utils/json.h"
#include <cstdint>

namespace qvac_grid {
// The number of frames to sample from a video. These defaults belong to this
// processor, not the shared decoder. The remaining video preprocessing
// options are independent.
std::int64_t qwen_vl_smart_nframes(const json::Value::Object& options,
                                  std::int64_t total_frames,double video_fps);
} // namespace qvac_grid
