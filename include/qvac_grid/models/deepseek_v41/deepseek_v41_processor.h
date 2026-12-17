#pragma once
#include "qvac_grid/multimodal/multimodal_processor.h"
#include <ATen/ATen.h>
#include <filesystem>

namespace qvac_grid {
struct ServerArgs;
struct DeepseekV41ImageConfig {
  std::int64_t patch_size{},downsample_ratio{},max_image_tokens{},min_pixels{},image_token_id{};
  std::optional<double> max_wh_ratio;
  static DeepseekV41ImageConfig load(const std::filesystem::path&);
  void validate() const;
};
struct DeepseekV41ImageGrid {std::int64_t height,width,llm_height,llm_width;};
DeepseekV41ImageGrid deepseek_v41_plan_image_grid(std::int64_t width,std::int64_t height,
                                               const DeepseekV41ImageConfig&);
std::vector<std::int64_t> deepseek_v41_image_token_types(std::int64_t h,std::int64_t w);
class DeepseekV41ImageProcessor {
 public:
  explicit DeepseekV41ImageProcessor(DeepseekV41ImageConfig config):config_(std::move(config)){config_.validate();}
  std::vector<MultimodalDataItem> prepare_artifact_batch(const std::vector<at::Tensor>&) const;
  MultimodalProcessorOutput compose(const std::vector<std::uint32_t>&,
                                   std::vector<MultimodalDataItem>) const;
 private:
  DeepseekV41ImageConfig config_;
};
std::unique_ptr<MultimodalProcessor> make_deepseek_v41_processor(const ServerArgs&);
std::string deepseek_v41_processor_fingerprint(const std::filesystem::path&,
    const json::Value&,std::string_view backend,bool disable_fast=false);
} // namespace qvac_grid
