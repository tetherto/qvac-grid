#pragma once
#include "qvac_grid/multimodal/multimodal.h"
#include "qvac_grid/model_executor/forward_mode.h"
#include <ATen/ATen.h>
namespace qvac_grid {
bool bypass_deepseek_v41_image_prefill(ForwardMode);
at::Tensor deepseek_v41_model_input_ids(const at::Tensor&,std::int64_t image_token_id,ForwardMode);
// Only model-owned IDs change. The scheduler's wide sentinels remain radix
// identities, including when predecessors arrive from an earlier image chunk.
at::Tensor deepseek_v41_language_ids(const at::Tensor&,std::int64_t image_token_id);
std::vector<std::int64_t> deepseek_v41_language_ids(
    const std::vector<std::int64_t>&,std::int64_t image_token_id);
std::pair<std::int64_t,std::int64_t> deepseek_v41_vision_grid(const MultimodalDataItem&);
} // namespace qvac_grid
