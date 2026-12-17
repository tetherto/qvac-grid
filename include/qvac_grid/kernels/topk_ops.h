#pragma once
#include "qvac_grid/kernels/aot_kernel_package.h"
#include <ATen/ATen.h>

namespace qvac_grid {
// Loads the packaged topk_v2 module after checking its device-derived cluster
// selectors. Shared by legacy consumers and the pooled DSA indexer.
std::unique_ptr<AotLibrary> load_topk_v2_module(const AotKernelPackage&, int device_index);
class TopkV2Ops final {
 public:
  TopkV2Ops(const AotKernelPackage& package, int device_index)
      : package_(package), device_index_(device_index) {}
  // plan_topk_v2, refreshed once per forward into retained storage.
  at::Tensor plan(const at::Tensor& lengths, at::Tensor output = {});
  // sgl-kernel's separate 2048-wide operators, used by short PAGED
  // extend and the unaligned pooled-group path.
  at::Tensor select(const at::Tensor& scores, const at::Tensor& lengths,
      std::int64_t topk, const at::Tensor& row_starts = {});
  // fast_topk_transform_fused(score, lengths, page_table_size_1,
  // cu_seqlens_q, topk, row_starts): rows select within
  // [row_starts, row_starts + lengths) and map through the page_size=1 table.
  at::Tensor transform_paged(const at::Tensor& scores, const at::Tensor& lengths,
      const at::Tensor& page_table, const at::Tensor& cu_seqlens_q,
      std::int64_t topk, const at::Tensor& row_starts = {});
  // dsa_topk_backend._topk_transform_v2_paged: the decode-shaped fused top-k
  // through the indexer's page_size-wide real page table, driven by the
  // per-forward plan(lengths). Scores are FP32 with unit column stride and a
  // row stride divisible by 4; lengths must be nonnegative.
  at::Tensor transform_paged_v2(const at::Tensor& scores, const at::Tensor& lengths,
      const at::Tensor& page_table, std::int64_t page_size, const at::Tensor& plan,
      std::int64_t topk);
  // An absent plan selects the ragged entry point, which mutates scores.
  void transform_kpool(const at::Tensor& scores, const at::Tensor& lengths,
      at::Tensor out, std::int64_t pool_size, const at::Tensor& token_seq_lens,
      const at::Tensor& page_table, const at::Tensor& offsets,
      const at::Tensor& row_starts, const at::Tensor& page_table_row_index,
      const at::Tensor& plan);
 private:
  void load_common_ops();
  const AotKernelPackage& package_;
  int device_index_;
  std::unique_ptr<AotLibrary> library_;
  std::unique_ptr<AotLibrary> common_ops_;
};
}  // namespace qvac_grid
