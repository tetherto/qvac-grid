#pragma once

#include <ATen/ATen.h>
#include <cstdint>
#include <vector>

namespace qvac_grid {

// One request-major extend's inputs, shared by its n-gram embedding layers.
// Windows retain raw tokens, including EOS; the embedding's hash applies its
// own EOS semantics. The owner must be replaced for every new forward.
class PackedNgramPlan {
 public:
  void prepare(const at::Tensor& tokens, const at::Tensor& state_indices,
               const std::vector<std::int32_t>& starts,
               const std::vector<std::int32_t>& lengths,
               const std::vector<std::vector<std::int64_t>>& initial_history,
               const at::Tensor& host_input = {});

  at::Tensor contexts;       // int64 [tokens, history width + 1], device
  at::Tensor host_tokens;    // owned upload source, or legacy device readback
  at::Tensor sequence_ids, token_offsets, starts_gpu, lengths_gpu, state_long;

 private:
  at::Tensor tokens_, state_indices_, metadata_host_, history_host_;
  std::vector<std::int32_t> starts_, lengths_;
  std::vector<std::vector<std::int64_t>> initial_history_;
};

}  // namespace qvac_grid
