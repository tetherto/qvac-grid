#pragma once

#include "qvac_grid/layers/attention/attention_backend.h"

#include <functional>

namespace qvac_grid {

// The attention facet of a speculative input for tree verification (custom
// mask, retrieve links, generate_attn_arg_prefill). The batch-lifecycle facet
// is SpecInput (spec_info.h). Attention dispatches on this phase contract,
// independently of the proposal algorithm. Existing prepared-plan adapters keep
// their own AttentionSpecInput while migrating.
struct SpecAttentionArgs {
  at::Tensor kv_indices, kv_indptr, qo_indptr, custom_mask;
};

// The FULL read boundary. The target supplies its existing request-table
// gather; the algorithm never owns or allocates KV.
using SpecReadStream = std::function<void(const at::Tensor& req_pool_indices,
    const at::Tensor& seq_lens, const at::Tensor& indptr, const at::Tensor& out)>;

struct TreeSpecInput : AttentionSpecInput {
  at::Tensor custom_mask;
  // Common tree attributes read by the target's hybrid attention backend.
  // Proposals own these tensors; the target owns recurrent scratch storage.
  at::Tensor retrieve_next_token, retrieve_next_sibling;
  SpecAttentionArgs attn_args;
  [[nodiscard]] virtual bool is_verify_input() const noexcept = 0;
  [[nodiscard]] virtual SpecAttentionArgs generate_attn_arg_prefill(
      const at::Tensor& req_pool_indices, const at::Tensor& paged_kernel_lens,
      std::int64_t paged_kernel_lens_sum, const SpecReadStream&) = 0;
};

}  // namespace qvac_grid
