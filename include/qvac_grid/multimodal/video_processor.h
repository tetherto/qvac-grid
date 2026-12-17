#pragma once

#include "qvac_grid/multimodal/video_decoder.h"
#include "qvac_grid/multimodal/image_normalization.h"
#include <array>

namespace qvac_grid {

// Prompt-independent result of video preprocessing. Metadata describes the
// source, not the sampled/temporally padded tensor (including for VFR media).
struct PreprocessedVideo {
  at::Tensor frames; // TCHW RGB uint8
  double fps = 0, duration = 0;
  std::int64_t total_num_frames = 0;
  std::vector<std::int64_t> frames_indices;
  std::string video_backend = "torchvision";
};

struct VideoPreprocessOptions {
  std::vector<std::int64_t> frame_indices;
  std::int64_t height = 0, width = 0;
};
PreprocessedVideo preprocess_video(VideoDecoder&, const VideoPreprocessOptions&,
    const std::function<bool()>& cancelled = {});

// Checkpoint/processor-owned values, deliberately without model defaults.
// The model processor supplies its resize policy. The shared backend owns
// normalization and temporal layout.
struct VideoProcessorConfig {
  std::int64_t patch_size, temporal_patch_size, merge_size;
  bool do_resize, do_rescale, do_normalize;
  std::int64_t resample;
  double rescale_factor;
  std::vector<float> mean, std;
};
struct VideoProcessorOutput {
  at::Tensor pixel_values_videos; // CPU float32 (uint8 if normalization/rescale off)
  std::array<std::int64_t,3> video_grid_thw;
  std::vector<double> timestamps;
};
using VideoResizePolicy = std::function<std::pair<std::int64_t,std::int64_t>(
    std::int64_t frames, std::int64_t height, std::int64_t width)>;

class VideoProcessor {
 public:
  explicit VideoProcessor(VideoProcessorConfig,
      at::Device processing_device = at::Device(at::kCPU));
  VideoProcessorOutput preprocess(const PreprocessedVideo&,
      const VideoResizePolicy&, const std::function<bool()>& cancelled = {}) const;
 private:
  VideoProcessorConfig config_;
  at::Device device_;
  ImageNormalization normalization_;
};

// Frame-pair timestamps: pad the last source index, then average the first and
// last timestamps in each temporal patch.
std::vector<double> video_timestamps(std::span<const std::int64_t> indices,
    double fps, std::int64_t temporal_patch_size);

} // namespace qvac_grid
