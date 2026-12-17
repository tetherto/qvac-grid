#pragma once
#include "qvac_grid/kernels/package_kernels.h"
#include <ATen/ATen.h>

namespace qvac_grid {
// Table storage must be CUDA-accessible (device or registered host memory).
// The caller owns the TP reduction of the gathered rows, then applies its
// replicated Engram wkv projection before gating.
at::Tensor deepseek_v41_engram_gather(
    const PackageKernels& kernels, const at::Tensor& weight,
    const at::Tensor& scales, const at::Tensor& ids, std::int64_t row_start,
    bool sort_ids);
at::Tensor deepseek_v41_engram_gate(
    const PackageKernels& kernels, const at::Tensor& residual,
    const at::Tensor& kv, const at::Tensor& q_weight, const at::Tensor& k_weight,
    double eps, double clamp_value = 1e-6,
    const at::Tensor& input_ids = {},
    std::optional<std::int64_t> image_token_id = std::nullopt);
}  // namespace qvac_grid

namespace qvac_grid {
// Per-request raw-token history for the Engram hasher. Hash metadata comes from
// the checkpoint tokenizer's normalized vocabulary and layer RNG, not from
// model-name constants. Restore from the retained prefix whenever a slot is
// rebound, forked or retracted; graph padding never commits.
class DeepseekV41EngramHistory {
 public:
  DeepseekV41EngramHistory(const PackageKernels& kernels, at::Tensor token_map,
      at::Tensor multipliers, at::Tensor primes, at::Tensor offsets,
      std::int64_t pad_id, std::int64_t request_slots);
  void restore(std::int64_t slot, const std::vector<std::int64_t>& prefix);
  void release(std::int64_t slot);
  at::Tensor decode(const at::Tensor& ids, const at::Tensor& positions,
                    const at::Tensor& slots, const at::Tensor& out_cache_loc);
  at::Tensor extend(const at::Tensor& ids, const at::Tensor& positions,
                    const at::Tensor& slots, const at::Tensor& starts,
                    const at::Tensor& lengths, const at::Tensor& out_cache_loc,
                    std::int64_t num_real, const at::Tensor& predecessors = {});
  [[nodiscard]] const at::Tensor& history() const { return history_; }
  struct VerifyHistory { at::Tensor hashes,tokens,slots,starts,locations; };
  VerifyHistory verify(const at::Tensor& ids,const at::Tensor& positions,
      const at::Tensor& slots,const at::Tensor& starts,const at::Tensor& locations);
  void commit_verified(const VerifyHistory& verified,const at::Tensor& commit_lengths);
 private:
  std::pair<at::Tensor,at::Tensor> hash(const at::Tensor& ids,
      const at::Tensor& positions, const at::Tensor& slots,
      const at::Tensor& starts, const at::Tensor& out_cache_loc,
      std::int64_t num_real, bool extend, const at::Tensor& predecessors = {});
  const PackageKernels* kernels_;
  at::Tensor token_map_, multipliers_, primes_, offsets_, history_;
  std::int64_t pad_id_, slots_;
};
}  // namespace qvac_grid
