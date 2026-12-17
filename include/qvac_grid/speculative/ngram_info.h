#pragma once

#include "qvac_grid/speculative/spec_input.h"

namespace qvac_grid {

// Tree metadata is forward-owned; the accepted-token relay is filtered/merged
// in scheduler row order. Graph storage, request rows and KV/recurrent pools
// stay with the target runner.
struct NgramVerifyInput final : TreeSpecInput {
  at::Tensor draft_token, positions, qo_indptr;
  at::Tensor retrieve_index;
  std::int64_t draft_token_num = 0;
  at::Tensor future_indices, new_seq_lens, accept_tokens, accept_lens;

  [[nodiscard]] std::int64_t max_tree_depth() const noexcept { return draft_token_num; }
  [[nodiscard]] std::int64_t tree_topk() const noexcept { return -1; }
  [[nodiscard]] bool is_verify_input() const noexcept override { return true; }
  [[nodiscard]] std::int64_t num_tokens_per_req() const noexcept override { return draft_token_num; }
  [[nodiscard]] std::int64_t num_tokens_for_logprob_per_req() const noexcept override { return draft_token_num; }
  [[nodiscard]] SpecAttentionArgs generate_attn_arg_prefill(
      const at::Tensor& req_pool_indices, const at::Tensor& paged_kernel_lens,
      std::int64_t paged_kernel_lens_sum, const SpecReadStream&) override;
  void filter_batch(const at::Tensor& indices);
  void merge_batch(const NgramVerifyInput&);
};

}  // namespace qvac_grid
