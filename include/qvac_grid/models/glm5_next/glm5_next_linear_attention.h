#pragma once
#include "qvac_grid/models/glm5_next/glm5_next_config.h"
#include "qvac_grid/layers/attention/kda_attn_backend.h"
#include "qvac_grid/layers/norm/fused_norm_gate.h"
#include "qvac_grid/layers/linear/linear.h"
#include "qvac_grid/model_loader/model_weights.h"
#include "qvac_grid/layers/attention/kda_fused_decode.h"

namespace qvac_grid {
class KDAPrefillGraphMetadata;
struct Glm5NextKDAProjections { at::Tensor qkv, beta, forget_gate, output_gate; };

// Projections/norm belong to the model; recurrence, convolution, prefix
// metadata and slot ownership stay shared.
class Glm5NextLinearAttention final {
 public:
  Glm5NextLinearAttention(ModelWeights& weights, const Glm5NextConfig& config,
      const QuantizationConfig* quant, std::string prefix, std::int64_t layer_id,
      std::size_t pool_layer, const PackageKernels* kernels, const AutotuneTable* tuning,
      at::Device device, LinearParallelGroup group = {},
      at::ScalarType params_dtype = at::kBFloat16,
      LinearAttnBackends = {"triton", "triton", "triton"});
  [[nodiscard]] KDAStateDescriptor state_descriptor() const;
  [[nodiscard]] Glm5NextKDAProjections input_projections(const at::Tensor& hidden) const;
  // Returns this rank's output. The decoder owns the reduction across ranks.
  [[nodiscard]] at::Tensor forward(const at::Tensor& hidden, ForwardBatch& forward,
      const GatedDeltaBatch& batch, MambaStatePool& pool,
      const KDATrackMetadata* track = nullptr, const KDAPrefillGraphMetadata* graph = nullptr) const;
 private:
  const PackageKernels* kernels_;
  const AutotuneTable* tuning_;
  at::ScalarType params_dtype_;
  std::int64_t heads_, dim_, conv_width_, global_heads_, layer_id_;
  std::size_t pool_layer_;
  double eps_;
  std::optional<double> lower_bound_;
  std::shared_ptr<FlashInferKDAPrefill> prefill_;
  bool fuse_all_, fuse_bfg_;
  std::unique_ptr<MergedColumnParallelRepeatedLinear> fused_a_;
  std::unique_ptr<ColumnParallelBatchedLinear> fused_b_;
  std::unique_ptr<QKVParallelLinear> qkv_;
  std::unique_ptr<ReplicatedLinear> fa_, ga_;
  std::unique_ptr<ColumnParallelLinear> fb_, gb_, beta_;
  std::unique_ptr<MergedColumnParallelLinear> conv_;
  std::unique_ptr<RowParallelLinear> out_;
  std::unique_ptr<FusedRMSNormGated> o_norm_;
  std::unique_ptr<KDAFusedDecode> fused_decode_;
  at::Tensor a_log_, dt_bias_;
  at::Tensor o_norm_weight_;  // o_norm.weight when no kernel package is loaded
  at::Tensor o_norm_weight_fp32_;  // For the verify kernel that applies the norm.
};
}  // namespace qvac_grid
