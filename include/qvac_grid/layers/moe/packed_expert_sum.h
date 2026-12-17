#pragma once
#include <ATen/ATen.h>

namespace qvac_grid {
class PackageKernels;
void prepare_packed_expert_sum(const PackageKernels&, std::int64_t hidden, std::int64_t top_k,
                               std::int64_t max_tokens);
// Negative destinations are dropped assignments. Accumulate in FP32 in slot
// order and apply scale before converting to the output dtype.
void sum_packed_expert_rows(const PackageKernels&, const at::Tensor& down, const at::Tensor& map,
                            const at::Tensor& ids, const at::Tensor& weights, float scale,
                            const at::Tensor& output);
} // namespace qvac_grid
