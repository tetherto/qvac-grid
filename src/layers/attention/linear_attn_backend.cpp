#include "qvac_grid/layers/attention/linear_attn_backend.h"

#include <stdexcept>

namespace qvac_grid {

LinearAttnBackends resolve_linear_attn_backends(
    const LinearAttnBackendOptions& options, std::string_view prefill_default) {
  LinearAttnBackends result;
  result.decode = options.decode.empty() ? options.backend : options.decode;
  result.prefill = !options.prefill.empty() ? options.prefill
      : !prefill_default.empty() ? std::string(prefill_default) : options.backend;
  // Unset verify follows decode for backends with their own verify kernel.
  result.verify = options.verify.empty()
      ? (result.decode == "flashinfer" || result.decode == "intel_xpu" ? result.decode
                                                                       : std::string("triton"))
      : options.verify;
  return result;
}

std::string flashinfer_kda_prefill_default(
    const LinearAttnBackendOptions& options, const KDAPrefillDomain& d) {
  if(d.safe_gate && options.backend=="triton" && !d.deterministic &&
      !d.two_batch_overlap && !d.full_prefill_graph && d.cuda &&
      d.device_major==10 && (d.device_minor==0 || d.device_minor==3))
    return "flashinfer";
  return {};
}
void validate_flashinfer_kda_prefill(std::int64_t chunk,
    bool two_batch_overlap, bool full_prefill_graph) {
  if(chunk<=0 || chunk%32)
    throw std::invalid_argument("FlashInfer KDA checkpoint interval must be positive and divisible by 32");
  if(two_batch_overlap)
    throw std::invalid_argument("FlashInfer KDA prefill does not support two-batch overlap");
  if(full_prefill_graph)
    throw std::invalid_argument("FlashInfer KDA prefill requires disabled or breakable prefill CUDA graphs");
}

std::string flashinfer_gdn_prefill_default(
    const LinearAttnBackendOptions& options, const GDNPrefillDomain& domain) {
  if (!options.prefill.empty() || options.backend != "triton" || domain.deterministic ||
      (domain.device_major != 9 && domain.device_major != 10)) return {};
  const bool blackwell = domain.device_major == 10;
  if (blackwell && domain.cuda_major < 13) return {};
  const auto expected = blackwell ? GDNPrefillDomain::StateDtype::BFloat16
                                  : GDNPrefillDomain::StateDtype::Float32;
  if (domain.dynamic_chunking || domain.chunk_size < 1 ||
      domain.chunk_size > (blackwell ? 8192 : 32768) || domain.key_dim != 128 ||
      domain.value_dim != 128 || domain.state_dtype != expected ||
      !domain.flashinfer_available) return {};
  return "flashinfer";
}

void validate_gdn_linear_attn_backends(const LinearAttnBackends& backends,
                                      bool deterministic) {
  if (deterministic && backends.prefill == "flashinfer")
    throw std::invalid_argument("FlashInfer GDN prefill is not supported with "
        "--enable-deterministic-inference. Use --linear-attn-prefill-backend triton.");
}

bool gdn_verify_tuples_enabled(const LinearAttnBackends& backends,
    std::int64_t speculative_topk, bool replayssm_spec) {
  // A configured non-Triton verify (even one the device substitutes with
  // Triton) keeps the snapshots.
  return speculative_topk == 1 && !replayssm_spec && backends.verify == "triton";
}

GDNKernelSelection resolve_gdn_kernels(
    const LinearAttnBackends& backends, const GDNKernelCapabilities& capabilities) {
  if ((backends.decode == "intel_xpu" || backends.prefill == "intel_xpu" ||
       backends.verify == "intel_xpu") && !capabilities.intel_xpu)
    throw std::invalid_argument("--linear-attn-backend intel_xpu requires Intel XPU");
  const auto select = [&](const std::string& name, bool prefill) -> std::string {
    if (name == "triton" || name == "intel_xpu") return name;
    if (name == "cutedsl" || name == "flashinfer") {
      if (!capabilities.cuda)
        throw std::invalid_argument("GDN " + name + " backend requires CUDA");
      if (prefill && name == "cutedsl" && !capabilities.cutedsl_prefill) return "triton";
      return name;
    }
    if (name == "helion")
      throw std::invalid_argument("The Helion linear-attention backend supports KDA only, not GDN.");
    throw std::invalid_argument("Unsupported GDN " + std::string(prefill ? "prefill" : "decode") +
                                " backend: " + name);
  };
  GDNKernelSelection result{select(backends.decode, false), select(backends.prefill, true)};
  // An explicit intel_xpu verify also takes tree verification. Otherwise this
  // follows the pin: verify=flashinfer alone does not construct a FlashInfer
  // kernel if neither decode nor prefill selected it.
  if (backends.verify == "intel_xpu")
    result.verify = result.tree_verify = "intel_xpu";
  else if (backends.verify != "triton" &&
      (backends.decode == "flashinfer" || backends.prefill == "flashinfer") &&
      capabilities.flashinfer_target_verify) result.verify = "flashinfer";
  return result;
}

}  // namespace qvac_grid
