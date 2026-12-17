#include "qvac_grid/models/deepseek_v4/deepseek_v4_bounded_topk.h"

#include "qvac_grid/kernels/deep_gemm_aot.h"
#include "qvac_grid/models/deepseek_v4/deepseek_aot_ops.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_stream_pool.h"

#include <c10/cuda/CUDAStream.h>

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <tuple>

namespace qvac_grid {
namespace {

constexpr std::int64_t kHeads = 64;
constexpr std::int64_t kHeadDim = 128;
constexpr std::int64_t kPageSize = 64;
constexpr std::int64_t kTopK = 512;
constexpr std::int64_t kCalibrationTokens = 8192;
constexpr std::int64_t kDefaultScoreBudgetMib = 64;
constexpr std::int64_t kDefaultCandidateCapacity = 4096;

std::int64_t score_budget_bytes() {
  constexpr std::int64_t kMib = 1024 * 1024;
  return kDefaultScoreBudgetMib * kMib;
}

std::int64_t candidate_capacity() {
  return kDefaultCandidateCapacity;
}

bool candidate_overflow(const at::Tensor &scores, const at::Tensor &threshold,
                        std::int64_t capacity) {
  const at::Tensor admitted =
      at::isfinite(scores).logical_and(scores.ge(threshold.unsqueeze(1)));
  return admitted.sum(1).gt(capacity).any().item<bool>();
}

struct CandidateState {
  at::Tensor values;
  at::Tensor indices;
};

CandidateState topk_candidates(at::Tensor scores, std::int64_t logical_offset,
                               std::int64_t topk) {
  const std::int64_t count = std::min(topk, scores.size(1));
  auto [values, indices] = at::topk(scores, count, 1, true, false);
  indices = indices + logical_offset;
  indices =
      at::where(at::isfinite(values), indices, at::full_like(indices, -1));
  if (count < topk) {
    values = at::cat({values, at::full({values.size(0), topk - count},
                                       -std::numeric_limits<float>::infinity(),
                                       values.options())},
                     1);
    indices = at::cat({indices, at::full({indices.size(0), topk - count}, -1,
                                         indices.options())},
                      1);
  }
  return {std::move(values), std::move(indices)};
}

void merge_candidates(CandidateState &state, CandidateState next,
                      std::int64_t topk) {
  if (!state.values.defined()) {
    state = std::move(next);
    return;
  }
  at::Tensor values = at::cat({state.values, next.values}, 1);
  at::Tensor indices = at::cat({state.indices, next.indices}, 1);
  auto [kept_values, kept_slots] = at::topk(values, topk, 1, true, false);
  state.values = std::move(kept_values);
  state.indices = indices.gather(1, kept_slots);
}

} // namespace

std::optional<detail::Dsv4BoundedTopKPlan> detail::make_dsv4_bounded_topk_plan(
    std::int64_t rows, std::int64_t page_count, std::int64_t heads,
    std::int64_t head_dim, std::int64_t page_size, std::int64_t topk,
    std::int64_t score_budget_bytes, std::int64_t candidate_capacity) {
  if (rows <= 0 || page_count <= 0 || heads != kHeads || head_dim != kHeadDim ||
      page_size != kPageSize || topk != kTopK || score_budget_bytes <= 0 ||
      candidate_capacity < topk) {
    return std::nullopt;
  }
  const std::int64_t pages_per_chunk =
      std::min(page_count, kCalibrationTokens / kPageSize);
  // Account for the dense bounded scoring window plus values/int64 indices
  // held by the current, next, concatenated and selected candidate sets.
  constexpr std::int64_t kCandidateCopies = 6;
  const std::int64_t score_bytes =
      pages_per_chunk * page_size * static_cast<std::int64_t>(sizeof(float));
  const std::int64_t candidate_bytes =
      kCandidateCopies * topk *
      static_cast<std::int64_t>(sizeof(float) + sizeof(std::int64_t));
  if (score_bytes >
      std::numeric_limits<std::int64_t>::max() - candidate_bytes) {
    return std::nullopt;
  }
  const std::int64_t bytes_per_row = score_bytes + candidate_bytes;
  const std::int64_t rows_per_chunk =
      std::min(rows, score_budget_bytes / bytes_per_row);
  if (rows_per_chunk <= 0)
    return std::nullopt;
  return detail::Dsv4BoundedTopKPlan{
      .rows_per_chunk = rows_per_chunk,
      .pages_per_chunk = pages_per_chunk,
      .candidate_capacity = candidate_capacity,
  };
}

std::optional<at::Tensor> try_dsv4_bounded_paged_topk(
    DeepseekAotOps &ops, DeepGemmAot &deep_gemm, const at::Tensor &query,
    const at::Tensor &fused_key_cache, const at::Tensor &weights,
    const at::Tensor &context_lengths, const at::Tensor &block_table,
    std::int64_t page_size, std::int64_t topk) {
  if (!query.is_cuda() || !fused_key_cache.is_cuda() || !weights.is_cuda() ||
      !context_lengths.is_cuda() || !block_table.is_cuda() ||
      query.scalar_type() != at::kFloat8_e4m3fn ||
      fused_key_cache.scalar_type() != at::kByte ||
      weights.scalar_type() != at::kFloat ||
      context_lengths.scalar_type() != at::kInt ||
      block_table.scalar_type() != at::kInt || query.dim() != 4 ||
      query.size(1) != 1 || query.size(2) != kHeads ||
      query.size(3) != kHeadDim || weights.dim() != 2 ||
      weights.sizes() != at::IntArrayRef({query.size(0), kHeads}) ||
      context_lengths.dim() != 1 || context_lengths.size(0) != query.size(0) ||
      block_table.dim() != 2 ||
      (block_table.size(0) != 1 && block_table.size(0) != query.size(0)) ||
      fused_key_cache.dim() != 2 ||
      fused_key_cache.size(1) != page_size * (kHeadDim + 4) ||
      !query.is_contiguous() || !fused_key_cache.is_contiguous() ||
      !weights.is_contiguous() || !context_lengths.is_contiguous() ||
      block_table.stride(1) != 1 ||
      query.get_device() != fused_key_cache.get_device() ||
      query.get_device() != weights.get_device() ||
      query.get_device() != context_lengths.get_device() ||
      query.get_device() != block_table.get_device() ||
      cuda_stream_is_capturing(
          c10::cuda::getCurrentCUDAStream(query.get_device()))) {
    return std::nullopt;
  }
  const auto plan = detail::make_dsv4_bounded_topk_plan(
      query.size(0), block_table.size(1), query.size(2), query.size(3),
      page_size, topk, score_budget_bytes(), candidate_capacity());
  if (!plan ||
      context_lengths.lt(0)
          .logical_or(context_lengths.gt(block_table.size(1) * page_size))
          .any()
          .item<bool>()) {
    return std::nullopt;
  }

  at::Tensor output =
      at::empty({query.size(0), topk}, context_lengths.options());
  const float negative_infinity = -std::numeric_limits<float>::infinity();
  for (std::int64_t row_begin = 0; row_begin < query.size(0);
       row_begin += plan->rows_per_chunk) {
    const std::int64_t row_count =
        std::min(plan->rows_per_chunk, query.size(0) - row_begin);
    const at::Tensor row_lengths =
        context_lengths.narrow(0, row_begin, row_count);
    CandidateState state;
    for (std::int64_t page_begin = 0; page_begin < block_table.size(1);
         page_begin += plan->pages_per_chunk) {
      const std::int64_t page_count =
          std::min(plan->pages_per_chunk, block_table.size(1) - page_begin);
      const std::int64_t token_begin = page_begin * page_size;
      const std::int64_t token_count = page_count * page_size;
      at::Tensor local_lengths = (row_lengths - token_begin)
                                     .clamp(0, token_count)
                                     .unsqueeze(1)
                                     .contiguous();
      at::Tensor table = block_table.size(0) == 1
                             ? block_table.narrow(1, page_begin, page_count)
                                   .repeat({row_count, 1})
                                   .contiguous()
                             : block_table.narrow(0, row_begin, row_count)
                                   .narrow(1, page_begin, page_count)
                                   .contiguous();
      at::Tensor scores = deep_gemm.fp8_paged_mqa_logits(
          query.narrow(0, row_begin, row_count).contiguous(), fused_key_cache,
          weights.narrow(0, row_begin, row_count).contiguous(), local_lengths,
          table, ops.paged_mqa_metadata(local_lengths), token_count);
      const at::Tensor columns =
          at::arange(token_count, row_lengths.options().dtype(at::kLong));
      scores.masked_fill_(columns.unsqueeze(0).ge(local_lengths.to(at::kLong)),
                          negative_infinity);

      if (state.values.defined()) {
        const at::Tensor threshold = std::get<0>(state.values.min(1));
        if (candidate_overflow(scores, threshold, plan->candidate_capacity)) {
          return std::nullopt;
        }
        scores.masked_fill_(at::isfinite(scores)
                                .logical_and(scores.ge(threshold.unsqueeze(1)))
                                .logical_not(),
                            negative_infinity);
      }
      CandidateState next = topk_candidates(scores, token_begin, topk);
      merge_candidates(state, std::move(next), topk);
      const at::Tensor threshold = std::get<0>(state.values.min(1));
      if (candidate_overflow(scores, threshold, plan->candidate_capacity)) {
        return std::nullopt;
      }
    }
    output.narrow(0, row_begin, row_count).copy_(state.indices.to(at::kInt));
  }
  return output;
}

} // namespace qvac_grid
