#pragma once
#include "qvac_grid/models/deepseek_v4/deepseek_aot_ops.h"
namespace qvac_grid {
// Hopper dense-block paged indexer: paged FP4 scores, block maxima and
// unordered top-k-v2, then sorted slot writeback. Visibility remains on the
// device.
class DeepseekV41PagedIndexer {
 public:
  DeepseekV41PagedIndexer(const PackageKernels& kernels, DeepseekAotOps& ops);
  at::Tensor scores(const at::Tensor& queries, const at::Tensor& weights,
      const at::Tensor& requests, const at::Tensor& request_table,
      const at::Tensor& lengths, const at::Tensor& cache,
      std::int64_t page_size, std::int64_t max_length, std::int64_t ratio,
      const at::Tensor& candidate_mask = {}) const;
  // Expand rounded scores for the FP32 block-max and top-k kernels.
  // Only columns inside each row's causal length are materialized.
  at::Tensor upcast_scores(const at::Tensor& logits, const at::Tensor& lengths,
                           const at::Tensor& keep = {}) const;
  at::Tensor publish_blocks(const at::Tensor& scores, const at::Tensor& lengths,
                            std::int64_t topk_blocks) const;
  static at::Tensor block_mask(const at::Tensor& blocks, std::int64_t width);
  // plan is prepared before scoring, not immediately before top-k.
  at::Tensor plan(const at::Tensor& lengths) const;
  at::Tensor select(const at::Tensor& scores, const at::Tensor& lengths,
      const at::Tensor& requests, const at::Tensor& request_table,
      const at::Tensor& plan, std::int64_t ratio, std::int64_t topk,
      bool mask_scores, at::Tensor raw_indices = {}) const;
  void finish(const at::Tensor& indices, const at::Tensor& scores,
      const at::Tensor& lengths, const at::Tensor& requests,
      const at::Tensor& request_table, at::Tensor pages, at::Tensor raw,
      std::int64_t ratio, bool mask_scores) const;
 private:
  const PackageKernels* kernels_;
  DeepseekAotOps* ops_;
  std::int64_t num_sms_;
};
}  // namespace qvac_grid
