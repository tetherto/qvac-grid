#pragma once

#include <ATen/ATen.h>

#include <cstdint>
#include <optional>

namespace qvac_grid {

class DeepGemmAot;
class DeepseekAotOps;

namespace detail {

struct Dsv4BoundedTopKPlan {
  std::int64_t rows_per_chunk{};
  std::int64_t pages_per_chunk{};
  std::int64_t candidate_capacity{};
};

// Returns a plan only for the packaged DeepSeek V4 C4 specialization:
// H=64, D=128, page=64 and K=512.
[[nodiscard]] std::optional<Dsv4BoundedTopKPlan> make_dsv4_bounded_topk_plan(
    std::int64_t rows, std::int64_t page_count, std::int64_t heads,
    std::int64_t head_dim, std::int64_t page_size, std::int64_t topk,
    std::int64_t score_budget_bytes, std::int64_t candidate_capacity);

} // namespace detail

// Exact bounded-memory paged C4 selection. The packaged SM90 DeepGEMM scorer
// is launched over bounded page windows; a calibration window establishes a
// safe per-row threshold, each later window contributes at most K candidates,
// and exact Top-K merge retains all possible global winners. A null result
// requests the existing dense fallback (unsupported shape or a threshold
// candidate-capacity overflow).
[[nodiscard]] std::optional<at::Tensor> try_dsv4_bounded_paged_topk(
    DeepseekAotOps &ops, DeepGemmAot &deep_gemm, const at::Tensor &query,
    const at::Tensor &fused_key_cache, const at::Tensor &weights,
    const at::Tensor &context_lengths, const at::Tensor &block_table,
    std::int64_t page_size, std::int64_t topk);

} // namespace qvac_grid
