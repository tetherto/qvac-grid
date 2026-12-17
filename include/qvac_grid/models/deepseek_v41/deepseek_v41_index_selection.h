#pragma once
#include <ATen/ATen.h>
namespace qvac_grid {
// Dense-block index selection for torch prefill. Hopper paged decode uses
// top-k v2 separately. Candidate block IDs live per forward.
at::Tensor deepseek_v41_candidate_blocks(const at::Tensor& scores,
    const at::Tensor& lengths, std::int64_t topk_blocks, std::int64_t block_size);
struct DeepseekV41IndexSelection { at::Tensor slots, positions; };
DeepseekV41IndexSelection deepseek_v41_select_indices(const at::Tensor& scores,
    const at::Tensor& lengths, const at::Tensor& slots, std::int64_t topk,
    const at::Tensor& candidates = {}, std::int64_t block_size = 8);
// Candidate top-k and prefill write on candidate-column scores ([rows,
// candidates*block_size] in block order, -inf where masked), as the candidate
// scoring returns them for a request of `width` keys.
DeepseekV41IndexSelection deepseek_v41_select_candidate_columns(const at::Tensor& columns,
    const at::Tensor& lengths, const at::Tensor& slots, std::int64_t topk, std::int64_t width,
    const at::Tensor& candidates, std::int64_t block_size);
// Full top-k with no candidate restriction and enough capacity for all keys.
DeepseekV41IndexSelection deepseek_v41_select_all_indices(const at::Tensor& lengths,
    const at::Tensor& page_table, std::int64_t max_keys,
    std::int64_t compressed_page_size, std::int64_t topk);
}  // namespace qvac_grid
