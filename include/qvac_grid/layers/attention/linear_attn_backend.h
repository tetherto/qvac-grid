#pragma once

#include <cstdint>
#include <string>
#include <string_view>

namespace qvac_grid {

// Per runner, including the draft runner; never process-global.
struct LinearAttnBackendOptions {
  std::string backend = "triton";
  std::string decode;
  std::string prefill;
  std::string verify;
};

struct LinearAttnBackends {
  std::string decode;
  std::string prefill;
  std::string verify;
};

[[nodiscard]] LinearAttnBackends resolve_linear_attn_backends(
    const LinearAttnBackendOptions& options, std::string_view prefill_default = {});

// Whether GDN target verify keeps the (u, k, g) tuples (gdn_verify_tuples.h)
// instead of per-draft state snapshots. The replay is bit-identical, so the
// tuples serve wherever they apply: a GDN model on CUDA verifying a linear
// draft chain (top-k 1) with the configured Triton verify kernel, without
// the ReplaySSM spec ring. Nothing else can rule the tuples
// out here: the native server runs the static verify layout and has
// no unified memory, AMD monokernel or buffered ReplaySSM decode ring.
[[nodiscard]] bool gdn_verify_tuples_enabled(const LinearAttnBackends& backends,
    std::int64_t speculative_topk, bool replayssm_spec);

struct KDAPrefillDomain {
  int device_major = 0, device_minor = 0;
  bool cuda = false, safe_gate = false, deterministic = false;
  bool two_batch_overlap = false, full_prefill_graph = false;
};
[[nodiscard]] std::string flashinfer_kda_prefill_default(
    const LinearAttnBackendOptions&, const KDAPrefillDomain&);
void validate_flashinfer_kda_prefill(std::int64_t chunk_size,
    bool two_batch_overlap, bool full_prefill_graph);

// Inputs to flashinfer_gdn_prefill_default, supplied by the
// runner's device, config, scheduling options and allocated state pool.
struct GDNPrefillDomain {
  int device_major = 0;
  int cuda_major = 0;
  bool deterministic = false;
  bool dynamic_chunking = false;
  std::int64_t chunk_size = 0;
  std::int64_t key_dim = 0;
  std::int64_t value_dim = 0;
  enum class StateDtype { Float32, BFloat16, Other } state_dtype = StateDtype::Other;
  bool flashinfer_available = false;
};

[[nodiscard]] std::string flashinfer_gdn_prefill_default(
    const LinearAttnBackendOptions& options, const GDNPrefillDomain& domain);
void validate_gdn_linear_attn_backends(const LinearAttnBackends& backends,
                                      bool deterministic);

// Selection is separate from kernel construction so the same policy is
// testable without CUDA. Kernel availability belongs to the package factory.
struct GDNKernelCapabilities {
  bool cuda = true;
  bool intel_xpu = false;
  bool cutedsl_prefill = false;
  bool flashinfer_target_verify = false;
};
struct GDNKernelSelection {
  std::string decode;
  std::string extend;
  std::string verify = "triton";
  // Tree drafts (a parent-token table) use this kernel instead of verify.
  std::string tree_verify = "triton";
  [[nodiscard]] std::string_view target_verify(bool has_parent) const {
    return has_parent ? std::string_view(tree_verify) : std::string_view(verify);
  }
};
[[nodiscard]] GDNKernelSelection resolve_gdn_kernels(
    const LinearAttnBackends& backends, const GDNKernelCapabilities& capabilities);

}  // namespace qvac_grid
