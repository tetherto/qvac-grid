#pragma once
#include "qvac_grid/models/deepseek_v4/deepseek_v4_serving_model_adapter.h"
namespace qvac_grid::detail {
// The DeepSeek V4 recipe adapter with the V4.1 model encoding.
class DeepseekV41ServingModelAdapter final : public DeepseekV4ServingModelAdapter {
 public:
  explicit DeepseekV41ServingModelAdapter(const std::filesystem::path& model = {})
      : DeepseekV4ServingModelAdapter("DeepseekV41ForCausalLM",model,
                                     deepseek_recipe::ModelVersion::V41) {}
  ImageSpeculativeMode image_speculative_mode(std::string_view algorithm) const noexcept override {
    return algorithm=="DSPARK" || algorithm=="dspark"
        ? ImageSpeculativeMode::PrefillOnly : ImageSpeculativeMode::Unsupported;
  }
  bool supports_image_chat() const noexcept override {return true;}
  std::unique_ptr<MultimodalProcessor> create_multimodal_processor(const ServerArgs&) const override;
  std::string_view image_placeholder() const noexcept override {return "<｜deepseek_image｜>";}
  ServingWarmupRequest process_server_warmup_request(const std::filesystem::path&,
      NativeTokenizerManager&,bool image_serving) const override;
};
}  // namespace qvac_grid::detail
