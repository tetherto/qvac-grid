#pragma once
#include "qvac_grid/layers/attention/linear_attn_backend.h"
#include "qvac_grid/layers/attention/gdn_attention_metadata.h"
#include "qvac_grid/layers/attention/flashinfer_kda_prefill.h"
#include <ATen/ATen.h>
#include "qvac_grid/layers/attention/kda_replayssm_ring.h"
#include <optional>

namespace qvac_grid {
class PackageKernels;
class AutotuneTable;

struct KDAOutput {
  at::Tensor output;
  at::Tensor chunk_states;
};

// KDA Triton kernels. Uses the shared Triton sidecar;
// weights and persistent state are supplied by the layer and MambaStatePool.
class KDAKernelDispatcher final {
 public:
  explicit KDAKernelDispatcher(const PackageKernels& kernels,
      LinearAttnBackends backends = {"triton", "triton", "triton"},
      std::optional<double> lower_bound = {});
  [[nodiscard]] bool supports_pdl() const noexcept { return pdl_; }
  // --linear-attn-verify-backend nv_cutedsl: the backend tries the fused
  // CuTe DSL verify (kda_cutedsl_verify.h) before this Triton kernel.
  [[nodiscard]] bool nv_cutedsl_verify() const noexcept { return nv_cutedsl_verify_; }
  [[nodiscard]] int device_major() const noexcept { return device_major_; }
  [[nodiscard]] at::Tensor decode(
      const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
      const at::Tensor& a, const at::Tensor& b, const at::Tensor& a_log,
      const at::Tensor& dt_bias, const at::Tensor& state,
      const GatedDeltaBatch& batch, std::optional<double> lower_bound) const;
  [[nodiscard]] at::Tensor packed_decode(
      const at::Tensor& qkv, const at::Tensor& a, const at::Tensor& b,
      const at::Tensor& a_log, const at::Tensor& dt_bias,
      const at::Tensor& state, const at::Tensor& indices) const;
  [[nodiscard]] at::Tensor target_verify(
      const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
      const at::Tensor& a, const at::Tensor& b, const at::Tensor& a_log,
      const at::Tensor& dt_bias, const at::Tensor& state,
      const at::Tensor& intermediate_states, const GatedDeltaBatch& batch,
      std::optional<double> lower_bound, const KDAReplaySSMRing& ring = {}) const;
  [[nodiscard]] at::Tensor fused_chain_verify(
      const at::Tensor& qkv, const at::Tensor& conv_weight,
      const at::Tensor& conv_state, const at::Tensor& conv_windows,
      const at::Tensor& a, const at::Tensor& b, const at::Tensor& a_log,
      const at::Tensor& dt_bias, const at::Tensor& state,
      const at::Tensor& intermediate_states, const GatedDeltaBatch& batch,
      std::optional<double> lower_bound) const;
  [[nodiscard]] KDAOutput extend(
      const AutotuneTable& tuning, const at::Tensor& q, const at::Tensor& k,
      const at::Tensor& v, const at::Tensor& a, const at::Tensor& b,
      const at::Tensor& a_log, const at::Tensor& dt_bias,
      const at::Tensor& state, const GatedDeltaBatch& batch,
      std::optional<double> lower_bound, const at::Tensor& track_state = {},
      const at::Tensor& track_chunk_idx = {},
      const FlashInferKDAPrefill::Checkpoints* checkpoints = nullptr,
      std::optional<std::int64_t> kernel_selection_chunks = {}) const;
 private:
  const PackageKernels& kernels_;
  bool pdl_;
  bool nv_cutedsl_verify_ = false;
  int device_major_ = 0;
  std::shared_ptr<FlashInferKDAPrefill> prefill_;
  std::optional<double> prefill_lower_bound_;
};
}  // namespace qvac_grid
