#pragma once

#include "qvac_grid/kernels/package_kernels.h"

#include <ATen/ATen.h>

#include <cstdint>
#include <functional>
#include <utility>
#include <vector>

namespace qvac_grid {

// One sequence of an extend batch that returns logprobs.
struct InputLogprobRow {
  std::int64_t extend_len = 0;
  // compute_extend_logprob_start_len: first extend-relative row whose input
  // logprob is returned (== extend_len when none are).
  std::int64_t extend_logprob_start = 0;
  std::uint32_t top_logprobs = 0;
  // extend_input_logprob_token_ids for this row: the prompt token each
  // logprob row predicts, zero-padded to extend_len - extend_logprob_start.
  std::vector<std::int64_t> token_ids;
};

struct InputLogprobOutput {
  // fp32 [rows, vocab]: logits of each row's last extend token.
  at::Tensor sampled_logits;
  // Per row: extend_len - extend_logprob_start logprobs.
  std::vector<std::vector<float>> token_logprobs;
  // Per row, per logprob position: the top_logprobs (token, logprob) pairs.
  std::vector<std::vector<std::vector<std::pair<std::uint32_t, float>>>> top_logprobs;
};

// Logits and input logprobs for an extend batch with return_logprob, with
// chunked logprobs (chunk size 2048 by default) and fast input logprobs:
//  - prune each sequence to its rows from the logprob start (or its last row),
//    and run the lm_head over the pruned rows in chunks of `chunk_size`;
//  - the sampled logits are each sequence's last pruned row;
//  - logprob rows are normalised with the Triton row_logsumexp kernel, or
//    row_logsumexp_topk (k = the chunk's max top_logprobs_num <= 8) whose
//    raw top values are normalised by subtraction; larger k takes torch.topk
//    of the raw logits.
class InputLogprobProcessor final {
 public:
  // logits(pruned hidden rows) -> fp32 [rows, vocab].
  using LogitsFn = std::function<at::Tensor(const at::Tensor& hidden_rows)>;

  explicit InputLogprobProcessor(const PackageKernels& kernels, std::int64_t chunk_size = 2048);

  explicit InputLogprobProcessor(const PackageKernels* kernels = nullptr, std::int64_t chunk_size = 2048);

  // hidden: [T, H] rows of the flattened extend batch, rows in batch order.
  [[nodiscard]] InputLogprobOutput forward(const at::Tensor& hidden,
                                           const std::vector<InputLogprobRow>& rows,
                                           const LogitsFn& logits,
                                           bool skip_chunking_for_dp_attn = false) const;

 private:
  // Per-row (max, logsumexp - max) and, for k > 0, the raw top-k.
  void normalize(const at::Tensor& logits, std::int64_t k, at::Tensor& row_max,
                 at::Tensor& row_log_sum, at::Tensor& top_values,
                 at::Tensor& top_indices) const;

  const PackageKernels* kernels_;
  std::int64_t chunk_size_;
};

}  // namespace qvac_grid
