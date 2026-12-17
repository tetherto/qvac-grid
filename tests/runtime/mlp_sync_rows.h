#pragma once
#include "qvac_grid/managers/mlp_sync_batch_info.h"

#include <sstream>
#include <stdexcept>

namespace mlp_sync_test {
inline qvac_grid::MLPSyncBatchRow row(int rank, int round) {
  qvac_grid::MLPSyncBatchRow result;
  result.num_tokens = round % 4 == 0 ? 0 : (rank * 11 + round * 3) % 37;
  result.num_tokens_for_logprob = result.num_tokens == 0 ? 0 : rank + 1;
  result.can_run_decode_cuda_graph = (rank + round) % 3 != 0;
  result.is_extend_in_batch = (rank + round) % 5 == 0;
  result.local_can_run_tbo = (rank + round) % 2 == 0;
  result.local_forward_mode = result.num_tokens == 0 ? qvac_grid::ForwardMode::IDLE :
      result.is_extend_in_batch ? qvac_grid::ForwardMode::EXTEND : qvac_grid::ForwardMode::DECODE;
  result.can_run_prefill_cuda_graph = (rank + round) % 7 != 0;
  result.prefill_cuda_graph_max_prefix_len = rank * 128 + round;
  result.can_run_draft_cuda_graph = (rank + round) % 6 != 0;
  result.is_health_check = round == 9 && rank % 2 == 0;
  result.attention_pairs = (std::int64_t{1} << 40) + rank * 17 + round;
  result.is_shutting_down = round == 15 && rank % 2 == 0;
  // Exercise lossless signed int64 framing independently of listener semantics.
  result.drain_state = round == 14 ? -1 : rank % 8;
  return result;
}
inline std::string fields(const qvac_grid::MLPSyncBatchInfo& info) {
  std::ostringstream out;
  const auto emit = [&](const auto& values) { for (const auto v : values) out << v << ' '; };
  emit(info.global_num_tokens); emit(info.global_num_tokens_for_logprob);
  emit(info.global_attention_pairs);
  emit(std::array<std::int64_t, 8>{info.can_run_decode_cuda_graph,
      info.can_run_draft_cuda_graph, info.can_run_prefill_cuda_graph,
      info.is_extend_in_batch, info.prefill_cuda_graph_max_prefix_len,
      info.any_health_check, info.any_shutting_down, info.need_idle_batch()});
  for (const auto& r : info.tp0_info) emit(r);
  return out.str();
}
inline void check(const qvac_grid::MLPSyncBatchInfo& info,
                  const qvac_grid::ParallelTopology& topology, int rank, int round) {
  if (info.sync_wait_seconds < 0 ||
      (topology.attn_dp_size() == 1 && info.sync_wait_seconds != 0))
    throw std::runtime_error("invalid MLP-sync wait accounting");
  std::vector<qvac_grid::MLPSyncBatchRow::Wire> rows;
  for (int r = 0; r < topology.tp_size(); ++r) rows.push_back(row(r, round).to_wire());
  const auto expected = topology.attn_dp_size() == 1
      ? qvac_grid::MLPSyncBatchInfo::finalize_local(row(rank, round))
      : qvac_grid::MLPSyncBatchInfo::from_gathered(topology, rows);
  if (fields(info) != fields(expected))
    throw std::runtime_error("MLP-sync values/rank order mismatch");
}
}  // namespace mlp_sync_test
