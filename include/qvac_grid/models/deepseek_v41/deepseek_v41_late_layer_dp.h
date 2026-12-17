#pragma once
#include "qvac_grid/layers/dp_attention.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_boundary.h"

#include <ATen/ATen.h>

#include <cstdint>
#include <optional>
#include <vector>

namespace qvac_grid {
struct ForwardBatch;

// Late-layer row counts under attention DP (attention TP 1): the late layers'
// MoE gather spans every DP rank, so each rank needs all ranks' tail row
// counts, exchanged in ForwardBatch::prepare_mlp_sync_batch. V4.1 here has
// neither a prefill graph nor DP with speculation, so an extend batch always
// carries the exchange; an in-forward gather (no exchange) is unreachable and
// rejected. Returns nullopt when the counts equal the early counts.
[[nodiscard]] std::optional<std::vector<std::int64_t>> deepseek_v41_late_layer_dp_counts(
    const ForwardBatch& batch, std::int64_t local_late_rows, const DeepseekV4DpAttention& dp);
// The batch's DP row facts the late layers replace, saved on entry. Restored
// by deepseek_v41_exit_late_layer_dp.
struct DeepseekV41LateLayerDpSaved {
  std::optional<std::vector<std::int64_t>> global_num_tokens_cpu, global_num_tokens_padded_cpu,
      global_num_tokens_for_logprob_cpu;
  at::Tensor global_num_tokens_gpu, global_num_tokens_for_logprob_gpu;
  std::int64_t global_dp_buffer_len = 0;
  std::optional<DpPaddingMode> dp_padding_mode;
  at::Tensor dp_local_start_pos, dp_local_num_tokens;
  std::optional<std::int32_t> global_num_token_non_padded_cpu;
  at::Tensor global_num_token_non_padded, num_token_non_padded;
};
[[nodiscard]] DeepseekV41LateLayerDpSaved deepseek_v41_enter_late_layer_dp(
    ForwardBatch& batch, const std::vector<std::int64_t>& counts, const DeepseekV4DpAttention& dp);
void deepseek_v41_exit_late_layer_dp(ForwardBatch& batch, DeepseekV41LateLayerDpSaved saved);
}  // namespace qvac_grid
