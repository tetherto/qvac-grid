#pragma once
#include "qvac_grid/model_loader/model_weights.h"
#include "qvac_grid/layers/attention/gated_delta_config.h"

namespace qvac_grid {
// Qwen3_5GatedDeltaNet parameter layout, also inherited by Qwen4Exp.
// Both families register the same loaders; the model owns checkpoint iteration.
// config_ holds rank-local heads after registration.
class GatedDeltaParameters {
 public:
  GatedDeltaParameters(ModelWeights& weights, const QuantizationConfig* quant_config,
      const std::string& prefix, GatedDeltaConfig config,
      const PackageKernels* kernels, const AutotuneTable* tuning,
      const at::Device& device, std::int64_t tp_rank = 0, std::int64_t tp_size = 1);

  // finalize_fused_in_proj: only unquantized BF16 input linears can alias
  // one packed backing allocation. Called after all weight loaders finish.
  void finalize_fused_in_proj();
  GatedDeltaConfig config_;
  MergedColumnParallelLinear in_proj_qkvz_;
  MergedColumnParallelLinear in_proj_ba_;
  RowParallelLinear out_proj_;
  at::Tensor conv_weight_, a_log_, dt_bias_, norm_weight_;
  at::Tensor fused_in_proj_weight_;
};
}  // namespace qvac_grid
