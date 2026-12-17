#pragma once

#include "qvac_grid/multimodal/multimodal.h"
#include "qvac_grid/multimodal/multimodal_processor.h"
#include "qvac_grid/multimodal/image_normalization.h"
#include "qvac_grid/tokenization/tokenizer.h"
#include "qvac_grid/layers/mrope_positions.h"
#include <ATen/ATen.h>
#include <filesystem>

namespace qvac_grid {

// Checkpoint-owned processor configuration. Shared HTTP/IPC/cache code does
// not select a processor by model name or know a model's patch dimensions.
struct QwenVLProcessorConfig {
  std::int64_t patch_size, temporal_patch_size, merge_size;
  std::int64_t min_pixels, max_pixels;
  std::int64_t image_token_id, vision_start_token_id, vision_end_token_id;
  std::vector<float> mean, std;
  double rescale_factor = 1.0/255.0;
  bool do_resize = true, do_rescale = true, do_normalize = true;
  std::int64_t resample = 3; // PIL BICUBIC, the processor default.
  static QwenVLProcessorConfig load(const std::filesystem::path& checkpoint);
  QwenVLProcessorConfig with_kwargs(const json::Value::Object& kwargs) const;
  void validate() const;
};

struct TimestampedVideoPrompt {
  std::vector<std::int64_t> input_ids;
  std::vector<std::array<std::int64_t,2>> offsets;
  std::vector<std::string> modalities;
};

class QwenVLImageProcessor {
 public:
  explicit QwenVLImageProcessor(QwenVLProcessorConfig config,
      at::Device processing_device = at::Device(at::kCPU));
  // Decoded CHW RGB uint8, independently owned. Outputs are CPU-owned.
  MultimodalProcessorOutput process(const std::vector<std::uint32_t>& ids,
      const std::vector<at::Tensor>& images,
      const json::Value::Object& kwargs = {}) const;
  MultimodalProcessorOutput process(std::string_view prompt, Tokenizer& tokenizer,
      const std::vector<at::Tensor>& images,
      const json::Value::Object& kwargs = {}) const;
  std::vector<MultimodalDataItem> prepare_artifact_batch(
      const std::vector<at::Tensor>& images,
      const json::Value::Object& kwargs = {}) const;
  MultimodalProcessorOutput compose(const std::vector<std::uint32_t>& ids,
      std::vector<MultimodalDataItem> artifacts,
      const json::Value::Object& kwargs = {}) const;
  MultimodalProcessorOutput compose_video(const std::vector<std::uint32_t>& ids,
      std::vector<MultimodalDataItem> artifacts, const Tokenizer& tokenizer,
      std::int64_t video_token_id) const;
  TimestampedVideoPrompt build_input_ids_with_timestamps(
      std::span<const std::uint32_t> prompt, const Tokenizer& tokenizer,
      std::span<const MRopeGrid> image_grid_thw,
      std::span<const MRopeGrid> video_grid_thw,
      const std::vector<std::vector<double>>& video_timestamps,
      std::int64_t video_token_id) const;
  MRopePositions compute_mrope_positions(std::span<const std::int64_t> input_ids,
      std::span<const MRopeGrid> image_grid_thw,
      std::span<const MRopeGrid> video_grid_thw, std::int64_t video_token_id) const;
 private:
  QwenVLProcessorConfig config_;
  at::Device processing_device_;
  ImageNormalization normalization_;
};

std::pair<std::int64_t,std::int64_t> qwen_vl_smart_resize(
    std::int64_t height, std::int64_t width, std::int64_t factor,
    std::int64_t min_pixels, std::int64_t max_pixels);

// Uses fixed Python class names and dependency versions as identity data.
// Native implementation names must never change the public cache identity.
std::string qwen_vl_processor_fingerprint(const std::filesystem::path& checkpoint,
    const json::Value& mm_process_config = {},std::string_view backend = "auto",
    std::optional<std::string> revision = std::nullopt);

std::unique_ptr<MultimodalProcessor> make_qwen_vl_processor(const ServerArgs& args);
std::unique_ptr<MultimodalProcessor> make_qwen_vl_processor_on_device(const ServerArgs&, at::Device processing_device);

} // namespace qvac_grid
