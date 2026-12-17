#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace qvac_grid {

// Inputs to the default attention backend selection.
// Platform capabilities come from startup discovery; model-specific overrides
// come from the adapter. Backend availability is checked by the registry after
// selection, never used to silently substitute a different default.
struct AttentionBackendDefaultContext {
  std::optional<std::string> out_of_tree_default;
  bool requires_flashinfer_cross_attention = false;
  bool use_mla_backend = false;
  bool is_sail = false;
  bool is_hopper_with_cuda_12_3 = false;
  bool is_sm100 = false;
  bool is_hip = false;
  bool is_mps = false;
  bool has_flashinfer = false;
  bool has_attention_sinks = false;
  bool has_asymmetric_kv = false;
  std::int64_t local_kv_heads = 0;
  std::optional<std::string> speculative_algorithm;
  std::optional<std::int64_t> speculative_eagle_topk;
  std::optional<std::int64_t> page_size;
};

// Populate platform predicates from the selected CUDA device and the CUDA
// toolchain the build uses. Model/config predicates remain the caller's
// inputs.
AttentionBackendDefaultContext cuda_attention_backend_default_context(int device);

inline std::string get_default_attn_backend(const AttentionBackendDefaultContext& c) {
  if (c.out_of_tree_default) return *c.out_of_tree_default;
  if (c.requires_flashinfer_cross_attention) return "flashinfer";
  if (!c.use_mla_backend) {
    const bool topk_one = !c.speculative_eagle_topk ||
        (*c.speculative_eagle_topk == 1 && (!c.page_size || *c.page_size == 1));
    if ((c.is_sail || c.is_hopper_with_cuda_12_3) && topk_one) return "fa3";
    // DFLASH's top-k is resolved after default selection. Keep its
    // case-insensitive name exception without validating other algorithms here.
    auto algorithm = c.speculative_algorithm.value_or("");
    for (auto& ch : algorithm)
      if (ch >= 'a' && ch <= 'z') ch = static_cast<char>(ch - 'a' + 'A');
    if (c.is_sm100 && topk_one &&
        (!c.speculative_algorithm || c.speculative_eagle_topk || algorithm == "DFLASH"))
      return c.has_asymmetric_kv ? "fa4" : "trtllm_mha";
    if (c.is_hip) return "aiter";
    if (c.is_mps) return "torch_native";
    return c.has_flashinfer && !c.has_attention_sinks ? "flashinfer" : "triton";
  }
  if (c.is_hopper_with_cuda_12_3) return "fa3";
  if (c.is_sm100) return "flashinfer";
  if (c.is_hip) return c.local_kv_heads == 128 || c.local_kv_heads == 16 ? "aiter" : "triton";
  if (c.is_mps) return "torch_native";
  return "triton";
}

}  // namespace qvac_grid
