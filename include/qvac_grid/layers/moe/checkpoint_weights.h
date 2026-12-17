#pragma once
#include "qvac_grid/layers/moe/fused_moe.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"

namespace qvac_grid {
// This runner loads whole experts (EP); it has no TP scale-grid refinement.
// Reject a TP partition before allocating or loading checkpoint weights.
inline void validate_block_fp8_expert_layout(
    const std::vector<std::int64_t>& gate, const std::vector<std::int64_t>& down,
    std::int64_t hidden, std::int64_t intermediate, std::int64_t block) {
  if (gate.size() != 2 || down.size() != 2 || hidden <= 0 || intermediate <= 0 || block <= 0)
    throw std::invalid_argument("block-FP8 MoE: invalid checkpoint dimensions");
  if (gate[0] != intermediate || down[1] != intermediate)
    throw std::invalid_argument("block-FP8 MoE: TP-sharded experts and checkpoint-block scale refinement are not ported; whole checkpoint experts are required");
  if (gate[1] != hidden || down[0] != hidden || hidden % block || intermediate % block)
    throw std::invalid_argument("block-FP8 MoE: runner requires block-aligned whole experts matching the configured hidden size");
}
// Allocate checkpoint-layout storage from metadata; model-level iteration is
// the sole producer of values. Standalone layer tests use the same mapping.
inline at::Tensor allocate_expert_parameter(
    TorchCheckpoint& checkpoint, ModelWeights& registry,
    const std::string& prefix, const std::string& suffix, bool down,
    std::int64_t first, std::int64_t count, const at::Device& device,
    bool reverse = false, bool as_float = false) {
  const auto info = checkpoint.tensor_info(prefix + "experts." +
      std::to_string(first) + (down ? ".down_proj." : ".gate_proj.") + suffix);
  at::ScalarType dtype;
  if (as_float || info.dtype == "F32") dtype = at::kFloat;
  else if (info.dtype == "F8_E4M3") dtype = at::kFloat8_e4m3fn;
  else if (info.dtype == "F8_E8M0") dtype = at::kFloat8_e8m0fnu;
  else if (info.dtype == "BF16") dtype = at::kBFloat16;
  else if (info.dtype == "F16") dtype = at::kHalf;
  else if (info.dtype == "U8") dtype = at::kByte;
  else throw std::invalid_argument("FusedMoE: unsupported checkpoint dtype " + info.dtype);
  auto shape = info.shape;
  if (shape.empty()) shape.push_back(1);
  if (!down) shape[0] *= 2;
  shape.insert(shape.begin(), count);
  auto tensor = at::empty(shape, at::TensorOptions().device(device).dtype(dtype));
  FusedMoE::register_expert_parameter(registry,
      prefix + (down ? "experts.w2_" : "experts.w13_") + suffix,
      tensor, first, 0, 1, reverse);
  return tensor;
}
inline void load_expert_checkpoint(ModelWeights& registry, TorchCheckpoint& checkpoint,
                                   const std::string& prefix) {
  std::set<std::string> loaded;
  for (const auto& name : checkpoint.tensor_names())
    if (name.starts_with(prefix + "experts."))
      registry.load_expert(name, [&] { return checkpoint.view(name); }, loaded);
  registry.finish(loaded);
}
// ModelOpt NVFP4 experts of a checkpoint source in their stored layout:
// packed gate/up and down weights, block scales, per-tensor global scales
// and input scales; gate precedes up in w13. The model's loader fills a
// source with a weight registry; a standalone source is read here.
inline Nvfp4MoeWeights bind_nvfp4_expert_source(const MoeWeightSource& s, std::int64_t num_experts,
                                                std::int64_t local_experts) {
  ModelWeights standalone;
  auto& registry = s.weights ? *s.weights : standalone;
  registry.expert_params_mapping = FusedMoE::make_expert_params_mapping(
      "gate_proj", "down_proj", "up_proj", num_experts);
  const auto allocate = [&](const std::string& suffix, bool down) {
    return allocate_expert_parameter(s.checkpoint, registry, s.prefix, suffix, down,
                                     s.first_expert, local_experts, s.device);
  };
  Nvfp4MoeWeights w;
  w.w13 = allocate("weight", false);
  w.w2 = allocate("weight", true);
  w.s13 = allocate("weight_scale", false);
  w.s2 = allocate("weight_scale", true);
  w.g13 = allocate("weight_scale_2", false);
  w.g2 = allocate("weight_scale_2", true).view({local_experts});
  w.input13 = allocate("input_scale", false);
  w.input2 = allocate("input_scale", true).view({local_experts});
  if (!s.weights) load_expert_checkpoint(standalone, s.checkpoint, s.prefix);
  return w;
}
// Points the registry's expert parameters at the prepared tensors, so the
// loader's checkpoint-layout copies are released.
inline void alias_prepared_experts(ModelWeights& registry, const std::string& prefix,
                                   const FusedMoE& layer) {
  for (const auto& [suffix, tensor] : std::vector<std::pair<std::string, const at::Tensor*>>{
           {"w13_weight", &layer.w13_weight}, {"w2_weight", &layer.w2_weight},
           {"w13_weight_scale", &layer.w13_weight_scale}, {"w2_weight_scale", &layer.w2_weight_scale},
           {"w13_weight_scale_2", &layer.w13_weight_scale_2},
           {"w2_weight_scale_2", &layer.w2_weight_scale_2}})
    registry.parameters.at(registry.name_mapper(prefix + "experts." + suffix))->data = *tensor;
}
} // namespace qvac_grid
