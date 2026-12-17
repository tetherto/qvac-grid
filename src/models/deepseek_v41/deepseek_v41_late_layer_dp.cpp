#include "qvac_grid/models/deepseek_v41/deepseek_v41_late_layer_dp.h"

#include "qvac_grid/model_executor/forward_batch.h"

#include <algorithm>
#include <numeric>
#include <stdexcept>

namespace qvac_grid {

std::optional<std::vector<std::int64_t>> deepseek_v41_late_layer_dp_counts(
    const ForwardBatch& batch, std::int64_t local_late_rows, const DeepseekV4DpAttention& dp) {
  const auto& early = batch.global_num_tokens_padded_cpu ? batch.global_num_tokens_padded_cpu
                                                         : batch.global_num_tokens_cpu;
  if (!early) return std::nullopt;
  if (local_late_rows < 0) throw std::invalid_argument("V4.1 late-layer rows must be nonnegative");
  std::vector<std::int64_t> counts;
  if (early->size() == 1) {
    // Local-only counts: no peer geometry to share.
    counts = {local_late_rows};
  } else {
    if (!batch.global_late_layer_num_tokens_cpu)
      throw std::logic_error("V4.1 late-layer DP counts were not exchanged by prepare_mlp_sync_batch");
    counts = *batch.global_late_layer_num_tokens_cpu;
    const auto& topology = dp.config.topology;
    if (counts.size() != early->size() ||
        static_cast<std::int64_t>(counts.size()) != topology.attn_dp_size() ||
        counts[topology.attn_dp_rank(dp.config.tp_rank)] != local_late_rows)
      throw std::logic_error("V4.1 exchanged late-layer rows do not match this forward's tail");
  }
  if (counts == *early) return std::nullopt;
  return counts;
}

DeepseekV41LateLayerDpSaved deepseek_v41_enter_late_layer_dp(
    ForwardBatch& batch, const std::vector<std::int64_t>& counts, const DeepseekV4DpAttention& dp) {
  const auto& topology = dp.config.topology;
  if (counts.empty() || (counts.size() != 1 &&
                         static_cast<std::int64_t>(counts.size()) != topology.attn_dp_size()) ||
      !batch.global_num_tokens_gpu.defined() ||
      batch.global_num_tokens_gpu.numel() != static_cast<std::int64_t>(counts.size()))
    throw std::invalid_argument("V4.1 late-layer DP counts do not match the batch");
  DeepseekV41LateLayerDpSaved saved{
      batch.global_num_tokens_cpu, batch.global_num_tokens_padded_cpu,
      batch.global_num_tokens_for_logprob_cpu, batch.global_num_tokens_gpu,
      batch.global_num_tokens_for_logprob_gpu, batch.global_dp_buffer_len, batch.dp_padding_mode,
      batch.dp_local_start_pos, batch.dp_local_num_tokens, batch.global_num_token_non_padded_cpu,
      batch.global_num_token_non_padded, batch.num_token_non_padded};
  batch.global_num_tokens_cpu = counts;
  // Fresh device counts: the early tensor is restored.
  auto gpu = at::empty_like(saved.global_num_tokens_gpu);
  write_dp_token_counts(gpu, counts, dp.kernels);
  batch.global_num_tokens_gpu = gpu;
  batch.global_num_tokens_padded_cpu = counts;
  // The MoE gatherv reads its sizes from the logprob counts when present.
  batch.global_num_tokens_for_logprob_cpu = counts;
  batch.global_num_tokens_for_logprob_gpu = gpu;
  batch.global_dp_buffer_len = std::accumulate(counts.begin(), counts.end(), std::int64_t{0});
  // Tail rows are real rows only, so the late layers gather variable lengths.
  batch.dp_padding_mode = DpPaddingMode::SUM_LEN;
  batch.dp_local_start_pos = at::Tensor{};
  batch.dp_local_num_tokens = at::Tensor{};
  // With attention TP 1 the invariant scalar also describes local MoE rows.
  const auto local = counts[counts.size() > 1 ? topology.attn_dp_rank(dp.config.tp_rank) : 0];
  if (batch.global_num_token_non_padded_cpu)
    batch.global_num_token_non_padded_cpu = static_cast<std::int32_t>(
        std::min<std::int64_t>(local, *batch.global_num_token_non_padded_cpu));
  if (batch.global_num_token_non_padded.defined()) {
    batch.global_num_token_non_padded = at::clamp_max(batch.global_num_token_non_padded, local);
    batch.num_token_non_padded = batch.global_num_token_non_padded;
  }
  return saved;
}

void deepseek_v41_exit_late_layer_dp(ForwardBatch& batch, DeepseekV41LateLayerDpSaved saved) {
  batch.global_num_tokens_cpu = std::move(saved.global_num_tokens_cpu);
  batch.global_num_tokens_padded_cpu = std::move(saved.global_num_tokens_padded_cpu);
  batch.global_num_tokens_for_logprob_cpu = std::move(saved.global_num_tokens_for_logprob_cpu);
  batch.global_num_tokens_gpu = std::move(saved.global_num_tokens_gpu);
  batch.global_num_tokens_for_logprob_gpu = std::move(saved.global_num_tokens_for_logprob_gpu);
  batch.global_dp_buffer_len = saved.global_dp_buffer_len;
  batch.dp_padding_mode = saved.dp_padding_mode;
  batch.dp_local_start_pos = std::move(saved.dp_local_start_pos);
  batch.dp_local_num_tokens = std::move(saved.dp_local_num_tokens);
  batch.global_num_token_non_padded_cpu = saved.global_num_token_non_padded_cpu;
  batch.global_num_token_non_padded = std::move(saved.global_num_token_non_padded);
  batch.num_token_non_padded = std::move(saved.num_token_non_padded);
}

}  // namespace qvac_grid
