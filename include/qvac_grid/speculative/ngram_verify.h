#pragma once

#include "qvac_grid/speculative/ngram_corpus.h"
#include "qvac_grid/speculative/ngram_info.h"

#include <tvm/ffi/c_api.h>

namespace qvac_grid {
class PackageKernels;

// Preallocated n-gram verify tensors and the per-step verify preparation. Owned
// by the speculative worker, with no model, draft runner or KV storage. The
// ordinary target ModelRunner consumes the returned NgramVerifyInput.
class NgramVerifyBuffers {
 public:
  NgramVerifyBuffers(const PackageKernels&, const at::Device&,
                     std::int64_t max_batch_size, std::int64_t draft_token_num);
  // Computed before the corpus's blocking accept/insert synchronization.
  [[nodiscard]] std::vector<at::Tensor> prefix_masks(
      std::span<const std::int64_t> seq_lens_cpu) const;
  [[nodiscard]] NgramVerifyInput prepare(const NgramCorpusResult&,
      const at::Tensor& seq_lens, const std::vector<at::Tensor>& prefix_masks);

 private:
  at::Device device_;
  std::int64_t max_batch_size_, draft_token_num_;
  TVMFFISafeCallType reconstruct_;
  at::Tensor draft_tokens_, retrieve_indexes_, retrieve_next_token_;
  at::Tensor retrieve_next_sibling_, positions_, tree_mask_;
};
}  // namespace qvac_grid
