#pragma once
#include "qvac_grid/layers/attention/gated_delta_config.h"
#include "qvac_grid/layers/attention/gdn_convolution.h"
#include "qvac_grid/layers/attention/gdn_replayssm_ring.h"
#include "qvac_grid/layers/attention/gdn_verify_tuples.h"
#include <array>
namespace qvac_grid {
class GDNKernelDispatcher;
class AutotuneTable;
struct GatedDeltaBatch;
struct GDNExtendInputs { at::Tensor q, k, v, g, beta; };
struct GDNCoreOutput { at::Tensor core, z; };
// Plain QKV split; normalization/gating remain with recurrence.
[[nodiscard]] std::array<at::Tensor, 3> split_gdn_qkv(const PackageKernels& kernels,
    const at::Tensor& mixed, std::int64_t heads, std::int64_t value_heads,
    std::int64_t key_dim, std::int64_t value_dim);
// Non-owning tensor handles supplied by the recurrent pool/backend. Verify
// writes candidate windows/states separately from the persistent SSM state.
struct GDNLayerState {
  at::Tensor convolution, temporal;
  at::Tensor intermediate_convolution, intermediate_temporal;
  // --enable-linear-replayssm-spec: the layer's request ring replaces the
  // per-draft snapshots (intermediate_temporal stays undefined).
  GDNReplaySSMRing replay;
  // The lossless tuple verify: the layer's (u, k, g) rows replace the
  // per-draft snapshots (intermediate_temporal stays undefined).
  GDNVerifyTuples tuples;
};
struct GDNCoreLayout {
  bool pdl = true;
  bool strided_verify_qkv = false;
  bool contiguous_extend_input = false;
  bool fused_extend_split = false;
  // Fixed-length graph adapter: extend runs the recurrent kernel instead of
  // the autotuned chunked recurrence.
  bool recurrent_extend = false;
};
// Per-call view of GDNAttnBackend's convolution/recurrence execution. Parameters
// stay with the model; state and metadata come from the backend/pools. This view
// owns no tensors and is never retained by graph callbacks.
class GDNBackendCore {
 public:
  GDNBackendCore(const PackageKernels& kernels, const GatedDeltaConfig& config,
      const at::Tensor& convolution_weight, const at::Tensor& a_log,
      const at::Tensor& dt_bias)
      : layer_kernels_(&kernels), config_(config), conv_weight_(convolution_weight),
        a_log_(a_log), dt_bias_(dt_bias) {}
  [[nodiscard]] GDNCoreOutput forward_core(const GDNKernelDispatcher& dispatcher,
      const AutotuneTable* tuning, const at::Tensor& qkvz, const at::Tensor& ba,
      const GatedDeltaBatch& batch, const GDNLayerState& state,
      GDNCoreLayout layout = {}) const;
  [[nodiscard]] GDNConvolutionOutput unpack_projections(
      const at::Tensor& qkvz, const at::Tensor& ba) const;
  [[nodiscard]] GDNCoreOutput decode_core(const GDNKernelDispatcher& dispatcher,
      const at::Tensor& qkvz, const at::Tensor& ba, const GatedDeltaBatch& batch,
      const at::Tensor& conv_state, const at::Tensor& ssm_state) const;
  [[nodiscard]] GDNCoreOutput verify_core(const GDNKernelDispatcher& dispatcher,
      const at::Tensor& qkvz, const at::Tensor& ba, const GatedDeltaBatch& batch,
      const at::Tensor& conv_state, const at::Tensor& ssm_state,
      const at::Tensor& conv_intermediate, const at::Tensor& ssm_intermediate,
      bool pdl, bool strided_qkv = false, const GDNReplaySSMRing& replay = {},
      const GDNVerifyTuples& tuples = {}) const;
  // Like causal_conv1d_fn, allocate a dense output for strided split inputs.
  [[nodiscard]] at::Tensor extend_convolution(const at::Tensor& mixed_qkv,
      const GatedDeltaBatch& batch, const at::Tensor& conv_state) const;
  [[nodiscard]] GDNExtendInputs prepare_extend(const at::Tensor& mixed_qkv,
      const at::Tensor& a, const at::Tensor& b, bool fused_split) const;
  [[nodiscard]] at::Tensor extend_recurrence(const GDNKernelDispatcher& dispatcher,
      const AutotuneTable& tuning, const GDNExtendInputs& inputs,
      const GatedDeltaBatch& batch, const at::Tensor& ssm_state) const;
 private:
  const PackageKernels* layer_kernels_;
  const GatedDeltaConfig& config_;
  const at::Tensor& conv_weight_;
  const at::Tensor& a_log_;
  const at::Tensor& dt_bias_;
};
}  // namespace qvac_grid
