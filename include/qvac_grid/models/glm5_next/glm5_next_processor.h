#pragma once

#include "qvac_grid/multimodal/multimodal_processor.h"
#include "qvac_grid/multimodal/image_normalization.h"
#include <ATen/ATen.h>
#include <filesystem>

namespace qvac_grid {

// transformers 5.19.0 Glm5NextImageProcessor, selected by processor_config.json.
// The image canvas is padded to the token budget; Qwen's resize is different.
struct Glm5NextProcessorConfig {
  std::int64_t patch_size = 14, temporal_patch_size = 2, merge_size = 2;
  std::int64_t patch_expand_factor = 1, min_image_tokens = 16, max_image_tokens = 8000;
  std::int64_t image_token_id = 0, image_start_token_id = 0, image_end_token_id = 0;
  std::int64_t spatial_merge_size = 2;
  std::vector<float> mean{0.48145466f,0.4578275f,0.40821073f};
  std::vector<float> std{0.26862954f,0.26130258f,0.27577711f};
  bool do_resize = true, do_rescale = true, do_normalize = true;
  std::int64_t resample = 3;
  double rescale_factor = 1.0 / 255.0;
  static Glm5NextProcessorConfig load(const std::filesystem::path&);
  Glm5NextProcessorConfig with_kwargs(const json::Value::Object&) const;
  void validate() const;
};

// Public component for deterministic smart_resize and canvas tests. Returns H,W.
std::pair<std::int64_t,std::int64_t> glm5_next_smart_resize(
    std::int64_t height,std::int64_t width,const Glm5NextProcessorConfig&);

class Glm5NextImageProcessor {
 public:
  explicit Glm5NextImageProcessor(Glm5NextProcessorConfig,
      at::Device processing_device = at::Device(at::kCPU));
  std::vector<MultimodalDataItem> prepare_artifact_batch(
      const std::vector<at::Tensor>& images,const json::Value::Object& kwargs = {}) const;
  MultimodalProcessorOutput compose(const std::vector<std::uint32_t>& ids,
      std::vector<MultimodalDataItem> artifacts) const;
  MultimodalProcessorOutput process(const std::vector<std::uint32_t>& ids,
      const std::vector<at::Tensor>& images,const json::Value::Object& kwargs = {}) const;
 private:
  Glm5NextProcessorConfig config_;
  at::Device processing_device_;
  ImageNormalization normalization_;
};

std::string glm5_next_processor_fingerprint(const std::filesystem::path&,
    const json::Value& process_config,std::string_view backend);
std::unique_ptr<MultimodalProcessor> make_glm5_next_processor(const ServerArgs&);
std::unique_ptr<MultimodalProcessor> make_glm5_next_processor_on_device(
    const ServerArgs&,at::Device);

} // namespace qvac_grid
