#pragma once

#include "qvac_grid/layers/attention/gdn_verify_tuples.h"
#include "qvac_grid/layers/attention/linear_attn_backend.h"
#include <ATen/ATen.h>
#include <memory>
#include <optional>

namespace qvac_grid {
class PackageKernels;
class AutotuneTable;
struct GatedDeltaBatch;
class FlashInferGDNKernel;
class FlashInferGDNPrefill;

struct GDNPreparedQKV { at::Tensor q, k, v; };
// gdn_prefill_qkv_prepare_fwd: [T,H,D] inputs, normalized Q/K and contiguous V.
// Temporary unnormalized copies do not escape this call.
[[nodiscard]] GDNPreparedQKV prepare_flashinfer_gdn_qkv(
    const PackageKernels& kernels, const at::Tensor& q,
    const at::Tensor& k, const at::Tensor& v);

// fla chunk_gated_delta_rule(q, k, v, g, beta, scale=K**-0.5,
// initial_state=ssm_states[cache_indices], inplace_final_state=True,
// cu_seqlens, use_qk_l2norm_in_kernel=True): the Triton extend path for gated
// delta-rule linear attention. q/k [1, T, H, K], v [1, T, HV, V]
// (BF16), g/beta [1, T, HV] (FP32); ssm_states [slots, HV, V, K] is updated
// in place at each sequence's batch.cache_indices slot. The kkt-solve launch
// replays the package's recorded autotune choice. Returns the output
// [1, T, HV, V] and the BF16 chunk states h [1, chunks, HV, V, K] (the
// prefix-cache checkpoint source).
struct ChunkGatedDeltaOutput {
  at::Tensor output;
  at::Tensor chunk_states;
};
// FLA chunk output, optionally into a paired destination through a device row
// map; unmapped calls retain the ordinary contiguous output allocation.
[[nodiscard]] at::Tensor chunk_gdn_output(const PackageKernels& kernels,
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const at::Tensor& h, const at::Tensor& g, const GatedDeltaBatch& batch,
    const at::Tensor& out = {}, const at::Tensor& output_indices = {});
[[nodiscard]] ChunkGatedDeltaOutput chunk_gated_delta_rule_fwd(
    const PackageKernels& kernels, const AutotuneTable& tuning, const at::Tensor& q,
    const at::Tensor& k, const at::Tensor& v, const at::Tensor& g, const at::Tensor& beta,
    const at::Tensor& ssm_states, const GatedDeltaBatch& batch);

// The recurrent launch config for the GDN gate (not KDA, CUDA): the value tile
// BV and num_warps of fused_sigmoid_gating_delta_rule_update_kernel. `n` is the
// sequence count, `target_verify` whether the launch caches intermediate
// states; the device supplies whether it is SM90 (compute capability major 9).
struct RecurrentLaunchConfig {
  std::int64_t block_v;
  std::int64_t num_warps;
};
[[nodiscard]] RecurrentLaunchConfig select_recurrent_launch_config(
    std::int64_t n, std::int64_t k, std::int64_t v, bool target_verify, int device_index);


struct GDNKernelConfig {
  at::Device device;
  std::int64_t key_heads, value_heads, key_dim, value_dim;
};

// GDNAttnBackend owns this dispatcher. Layers supply their parameters; state
// and request metadata remain owned by the backend/pools.
class GDNKernelDispatcher {
 public:
  explicit GDNKernelDispatcher(const PackageKernels& kernels,
      LinearAttnBackends backends = {"triton", "triton", "triton"},
      std::optional<GDNKernelConfig> config = std::nullopt);
  ~GDNKernelDispatcher();
  [[nodiscard]] bool extend_uses_state_checkpoints() const {
    return selection_.extend == "flashinfer";
  }

  [[nodiscard]] at::Tensor packed_decode(
      const at::Tensor& mixed_qkv, const at::Tensor& a, const at::Tensor& b,
      const at::Tensor& a_log, const at::Tensor& dt_bias,
      const at::Tensor& ssm_states, const at::Tensor& cache_indices,
      std::int64_t key_heads, std::int64_t key_dim, std::int64_t value_dim) const;

  // Writes either the per-draft states `intermediate_states` [rows, steps,
  // HV, V, K] or, for the lossless tuple verify, the layer's `tuples` (then
  // `intermediate_states` is undefined). The tuples need the Triton verify
  // kernel and a linear chain.
  [[nodiscard]] at::Tensor target_verify(
      const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
      const at::Tensor& a, const at::Tensor& b,
      const at::Tensor& a_log, const at::Tensor& dt_bias,
      const at::Tensor& ssm_states, const at::Tensor& intermediate_states,
      const GatedDeltaBatch& batch, bool pdl,
      const GDNVerifyTuples& tuples = {}) const;
  [[nodiscard]] const GDNKernelSelection& selection() const noexcept { return selection_; }

  [[nodiscard]] ChunkGatedDeltaOutput extend(
      const AutotuneTable& tuning, const at::Tensor& q, const at::Tensor& k,
      const at::Tensor& v, const at::Tensor& g, const at::Tensor& beta,
      const at::Tensor& ssm_states, const GatedDeltaBatch& batch) const;

  // Fixed-length recurrent extend used by the existing dynamic-state graph
  // adapter: the FLA fused_recurrent_gated_delta_rule_fwd kernel, with indexed
  // pool gather/scatter. Distinct from chunk extend; no state checkpoints.
  [[nodiscard]] at::Tensor recurrent_extend(
      const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
      const at::Tensor& g, const at::Tensor& beta,
      const at::Tensor& ssm_states, const at::Tensor& cache_indices) const;

 private:
  const PackageKernels& kernels_;
  GDNKernelSelection selection_;
  bool flashinfer_state_pool_ = false;
#ifdef QVAC_GRID_ENABLE_FLASHINFER_GDN_AOT
  std::unique_ptr<FlashInferGDNKernel> flashinfer_;
  std::unique_ptr<FlashInferGDNPrefill> flashinfer_prefill_;
#endif
};
}  // namespace qvac_grid
