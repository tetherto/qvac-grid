#include "qvac_grid/models/deepseek_v41/deepseek_v41_parameters.h"
namespace qvac_grid {
void DeepseekV41Parameters::enable_vision(const PackageKernels* kernels) {
  if(loaded_)throw std::logic_error("V4.1 vision must be registered before checkpoint loading");
  if(vision_)throw std::logic_error("V4.1 vision is already registered");
  if(config_.at("vision_n_layers").integer()<=0)return;
  const auto device=tensor("model.norm.weight").device();
  vision_=std::make_unique<DeepseekV41VisionModel>(parameters_,config_,device,kernels);
  for(std::int64_t i=0;i<config_.at("num_hidden_layers").integer();++i) {
    const auto name="model.layers."+std::to_string(i)+".mlp.gate.e_score_correction_bias_vl";
    auto& weight=tensors_[name];weight=at::empty({config_.at("n_routed_experts").integer()},
        at::TensorOptions().device(device).dtype(at::kFloat));
    parameters_.add(name,weight);
  }
}
} // namespace qvac_grid
