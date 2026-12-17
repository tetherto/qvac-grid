#pragma once

#include "qvac_grid/distributed/parallel_topology.h"
#include "qvac_grid/model_executor/forward_mode.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <functional>
#include <span>
#include <stdexcept>
#include <vector>

namespace qvac_grid {

// MLPSyncBatchInfo's fixed int64 wire row. Transport is separate: both CPU
// scheduler IPC and device collectives use these columns and the attention
// group's leader row, never a sum of tokens replicated over attention TP ranks.
struct MLPSyncBatchRow {
  std::int64_t num_tokens = 0;
  std::int64_t num_tokens_for_logprob = 0;
  bool can_run_decode_cuda_graph = true;
  bool is_extend_in_batch = false;
  bool local_can_run_tbo = true;
  ForwardMode local_forward_mode = ForwardMode::IDLE;
  bool can_run_prefill_cuda_graph = false;
  std::int64_t prefill_cuda_graph_max_prefix_len = 0;
  bool can_run_draft_cuda_graph = true;
  bool is_health_check = false;
  std::int64_t attention_pairs = 0;
  bool is_shutting_down = false;
  std::int64_t drain_state = 0;

  using Wire = std::array<std::int64_t, 13>;
  [[nodiscard]] Wire to_wire() const {
    return {num_tokens, num_tokens_for_logprob, can_run_decode_cuda_graph,
            is_extend_in_batch, local_can_run_tbo, static_cast<std::int64_t>(local_forward_mode),
            can_run_prefill_cuda_graph, prefill_cuda_graph_max_prefix_len,
            can_run_draft_cuda_graph, is_health_check, attention_pairs,
            is_shutting_down, drain_state};
  }
};

struct MLPSyncBatchInfo {
  using Exchange = std::function<std::vector<MLPSyncBatchRow::Wire>(
      const MLPSyncBatchRow::Wire&)>;
  std::vector<MLPSyncBatchRow::Wire> tp0_info;
  std::vector<std::int64_t> global_num_tokens;
  std::vector<std::int64_t> global_num_tokens_for_logprob;
  std::vector<std::int64_t> global_attention_pairs;
  bool can_run_decode_cuda_graph = true;
  bool can_run_draft_cuda_graph = true;
  bool can_run_prefill_cuda_graph = true;
  bool is_extend_in_batch = false;
  std::int64_t prefill_cuda_graph_max_prefix_len = 0;
  bool any_health_check = false;
  bool any_shutting_down = false;
  double sync_wait_seconds = 0.0;

  // DP1 skips communication, even when attention TP > 1. Use this rank's local
  // metadata, not another TP rank's leader row.
  [[nodiscard]] static MLPSyncBatchInfo finalize_local(const MLPSyncBatchRow& local) {
    const std::array<MLPSyncBatchRow::Wire, 1> rows{local.to_wire()};
    return from_gathered(ParallelTopology(1), rows);
  }

  [[nodiscard]] static MLPSyncBatchInfo synchronize(
      const ParallelTopology& topology, const MLPSyncBatchRow& local,
      const Exchange& exchange) {
    if (topology.attn_dp_size() == 1)
      return finalize_local(local);
    if (!exchange)
      throw std::invalid_argument("attention DP requires an MLP-sync transport");
    const auto begin = std::chrono::steady_clock::now();
    auto result = from_gathered(topology, exchange(local.to_wire()));
    result.sync_wait_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - begin).count();
    return result;
  }

  // Gathered rows are ordered by TP rank. All physical ranks participate,
  // including idle attention shards. Fixed one-node membership needs no
  // elastic inactive-rank replacement; elasticity is outside this topology.
  [[nodiscard]] static MLPSyncBatchInfo from_gathered(
      const ParallelTopology& topology, std::span<const MLPSyncBatchRow::Wire> rows) {
    if (rows.size() != static_cast<std::size_t>(topology.tp_size()))
      throw std::invalid_argument("MLP sync requires one row per TP rank");
    MLPSyncBatchInfo result;
    for (std::int64_t dp = 0; dp < topology.attn_dp_size(); ++dp) {
      const auto& row = rows[topology.scheduler_leader(dp)];
      result.tp0_info.push_back(row);
      result.global_num_tokens.push_back(row[0]);
      result.global_num_tokens_for_logprob.push_back(row[1]);
      result.can_run_decode_cuda_graph &= row[2] != 0;
      result.is_extend_in_batch |= row[3] != 0;
      result.can_run_prefill_cuda_graph &= row[6] != 0;
      result.prefill_cuda_graph_max_prefix_len =
          std::max(result.prefill_cuda_graph_max_prefix_len, row[7]);
      result.can_run_draft_cuda_graph &= row[8] != 0;
      result.any_health_check |= row[9] != 0;
      result.global_attention_pairs.push_back(row[10]);
      result.any_shutting_down |= row[11] != 0;
    }
    return result;
  }

  // TP CPU-group all-gather of one int64 per rank over this host exchange (one
  // wire row per TP rank, the value in its first column).
  [[nodiscard]] static std::function<std::vector<std::int64_t>(std::int64_t)>
  tp_cpu_all_gather(Exchange exchange) {
    if (!exchange) throw std::invalid_argument("TP CPU gather requires an MLP-sync transport");
    return [exchange = std::move(exchange)](std::int64_t value) {
      MLPSyncBatchRow::Wire row{};
      row[0] = value;
      std::vector<std::int64_t> values;
      for (const auto& peer : exchange(row)) values.push_back(peer[0]);
      return values;
    };
  }

  [[nodiscard]] bool need_idle_batch() const {
    return std::any_of(global_num_tokens.begin(), global_num_tokens.end(),
                       [](auto tokens) { return tokens > 0; });
  }
};

}  // namespace qvac_grid
