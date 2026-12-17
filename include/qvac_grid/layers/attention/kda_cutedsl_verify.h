#pragma once
#include "qvac_grid/layers/attention/kda_replayssm_ring.h"
#include <ATen/ATen.h>
#include <optional>
#include <string>

namespace qvac_grid {
class PackageKernels;

// The KDA nv_cutedsl target-verify path (--linear-attn-verify-backend
// nv_cutedsl): fused_kda_decode_mtp_dspark, compiled by the sidecar's
// sglang_kda_mtp_verify recipe for the exact tensor layouts of the call.
// Persistent recurrent and convolution states are read-only; every post-token
// state and window goes to the speculative scratch. Calls outside the
// supported contract take the Triton verify kernel.
struct KDACuteDslVerifyInputs {
  at::Tensor mixed_qkv;          // [T, q_dim + k_dim + v_dim] BF16
  at::Tensor a, b;               // forget gate [.., T, H*K], beta [.., T, H]
  at::Tensor conv_weight;        // [channels, width] FP32, no bias
  at::Tensor conv_states;        // [slots, width - 1, channels]
  at::Tensor ssm_states;         // [slots, H, V, K] FP32
  at::Tensor intermediate_ssm;   // [rows, steps, H, V, K] FP32
  at::Tensor intermediate_conv;  // [rows, steps, width - 1, channels]
  std::int64_t draft_tokens = 0;
  bool has_parent = false;       // retrieve_parent_token (tree verify)
  bool has_bias = false;
  std::optional<double> lower_bound;
  // With both tensors the kernel also applies the gated output RMSNorm.
  at::Tensor output_norm_gate = {};    // [T, H*V] BF16 logits of its sigmoid
  at::Tensor output_norm_weight = {};  // [V] FP32
  double output_norm_eps = 0;
  // ReplaySSM: one layer's ring, at the rows of the intermediate indices. Its
  // raw inputs replace the per-step recurrent states of intermediate_ssm.
  KDAReplaySSMRing ring = {};
  [[nodiscard]] bool output_norm() const {
    return output_norm_gate.defined() && output_norm_weight.defined();
  }
};

// Whether the fused CuTe DSL verify kernel accepts these inputs; ragged
// layouts are not supported. `device_major` is the compute capability
// major of the device.
[[nodiscard]] bool kda_nv_cutedsl_verify_supported(int device_major,
                                                   const KDACuteDslVerifyInputs&);

struct KDACuteDslVerifyCall {
  // The 28 kernel arguments in the compiled kernel's order, including
  // placeholders for unused ring and output-norm operands.
  std::vector<at::Tensor> arguments;
  at::Tensor output;
  std::string entry;  // sidecar request; identifies the compiled module
};
// Builds the call exactly as fused_kda_decode_mtp_dspark does (no CUDA).
[[nodiscard]] KDACuteDslVerifyCall make_kda_nv_cutedsl_verify_call(
    const KDACuteDslVerifyInputs&, const at::Tensor& a_log, const at::Tensor& dt_bias,
    const at::Tensor& intermediate_indices, const at::Tensor& cache_indices,
    const at::Tensor& query_start_loc);

// Compiles (sidecar, outside capture) or reuses the module and launches it.
// Returns the core output [1, T, H, V], normalized when output_norm().
[[nodiscard]] at::Tensor kda_nv_cutedsl_verify(const PackageKernels&,
    const KDACuteDslVerifyInputs&, const at::Tensor& a_log, const at::Tensor& dt_bias,
    const at::Tensor& intermediate_indices, const at::Tensor& cache_indices,
    const at::Tensor& query_start_loc);
}  // namespace qvac_grid
