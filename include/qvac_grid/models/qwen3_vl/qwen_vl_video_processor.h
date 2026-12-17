#pragma once

#include "qvac_grid/utils/json.h"
#include "qvac_grid/multimodal/video_processor.h"

namespace qvac_grid {
struct QwenVLVideoProcessorConfig {
  VideoProcessorConfig processor;
  std::int64_t min_pixels, max_pixels, max_video_tokens = 768;
  bool cap_pixels_per_frame = false;
  static QwenVLVideoProcessorConfig load(const std::filesystem::path&,
      const json::Value::Object& kwargs = {});
};
// Processor policy hooks belong to the processor, not the language/vision
// model.
VideoPreprocessOptions qwen_vl_video_preprocess_options(const VideoMetadata&,
    const json::Value::Object& options = {}, std::int64_t image_factor = 28);
std::pair<std::int64_t,std::int64_t> qwen_vl_video_smart_resize(
    std::int64_t frames,std::int64_t height,std::int64_t width,
    const VideoProcessorConfig&,std::int64_t min_pixels,std::int64_t max_pixels,
    bool cap_pixels_per_frame = false,std::int64_t max_video_tokens = 768);
} // namespace qvac_grid
