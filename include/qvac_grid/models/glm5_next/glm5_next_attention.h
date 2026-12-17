#pragma once

#include "qvac_grid/models/glm5_next/glm5_next_config.h"
#include "qvac_grid/layers/attention/dsa_indexer.h"
#include "qvac_grid/layers/radix_attention.h"
#include "qvac_grid/layers/norm/rms_norm.h"

namespace qvac_grid {
struct Glm5NextMlaProjections { at::Tensor q_lora, query, latent; };
// Model-owned MLA projections of a GLM5-Next attention layer.
// The attention backend owns dense/sparse selection, indices and attention;
// the DSATokenToKVPool owns KV storage.
class Glm5NextAttention final {
 public:
  Glm5NextAttention(ModelWeights&, const Glm5NextConfig&, const QuantizationConfig*,
      const std::string& prefix, std::int64_t layer, const PackageKernels&,
      const at::Device&, LinearParallelGroup = {}, bool is_nextn = false);
  // The draft owns indexer weights even though it normally reuses MTP carry.
  bool should_run_indexer(const at::Tensor& carried_topk = {}) const;
  Glm5NextMlaProjections project(const at::Tensor&, bool absorbed = true) const;
  at::Tensor absorb_query(const at::Tensor&) const;
  at::Tensor expand_kv(const at::Tensor&) const;
  at::Tensor output_projection(const at::Tensor&, bool absorbed) const;
  at::Tensor forward(const at::Tensor&, ForwardBatch&, DSATokenToKVPool&,
      TopkV2Ops&, at::Tensor& carried_topk) const;
 private:
  const PackageKernels& kernels_;
  std::int64_t heads_, q_rank_, kv_rank_, q_dim_, v_dim_, layer_;
  bool use_gdc_ = false, is_nextn_ = false;
  TVMFFISafeCallType fused_a_gemm_ = nullptr, q_b_gemm_ = nullptr;
  std::unique_ptr<ReplicatedLinear> fused_a_;
  std::unique_ptr<ColumnParallelLinear> q_b_, kv_b_;
  std::unique_ptr<RowParallelLinear> out_;
  std::unique_ptr<RMSNorm> q_norm_, kv_norm_;
  std::unique_ptr<DsaIndexerKPool> indexer_;
  RadixAttention mqa_, mha_;
  at::Tensor w_kc_, w_vc_;
};
}  // namespace qvac_grid
