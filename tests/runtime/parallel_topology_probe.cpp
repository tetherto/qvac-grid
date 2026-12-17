#include "qvac_grid/distributed/parallel_topology.h"
#include "qvac_grid/managers/mlp_sync_batch_info.h"

#include <functional>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace {
void require(bool value) {
  if (!value) throw std::runtime_error("parallel topology assertion failed");
}
void rejects(const std::function<void()>& operation) {
  try { operation(); }
  catch (const std::invalid_argument&) { return; }
  throw std::runtime_error("invalid topology accepted");
}
void smoke() {
  using qvac_grid::ParallelTopology;
  for (const auto sizes : {std::array<int, 3>{0, 1, 1}, {-1, 1, 1}, {8, 0, 1},
                            {8, 3, 1}, {8, 2, 3}, {4, 8, 1}, {8, 1, 0}})
    rejects([&] { ParallelTopology x(sizes[0], sizes[1], sizes[2]); });
  const ParallelTopology x(8, 2, 4);
  require(x.attn_tp_ranks(5) == std::vector<std::int64_t>({4, 5, 6, 7}));
  require(x.moe_tp_ranks(5) == std::vector<std::int64_t>({4, 5}));
  require(x.moe_ep_ranks(5) == std::vector<std::int64_t>({1, 3, 5, 7}));
  require(x.scheduler_leader(1) == 4);
  rejects([&] { (void)x.attn_tp_rank(-1); });
  rejects([&] { (void)x.moe_ep_rank(8); });
  rejects([&] { (void)x.scheduler_leader(2); });
  rejects([&] { (void)qvac_grid::MLPSyncBatchInfo::from_gathered(x, {}); });
  qvac_grid::MLPSyncBatchRow row;
  require(row.to_wire() == qvac_grid::MLPSyncBatchRow::Wire{
      0, 0, 1, 0, 1, 4, 0, 0, 1, 0, 0, 0, 0});
  row.num_tokens = 17;
  row.num_tokens_for_logprob = 3;
  row.can_run_decode_cuda_graph = false;
  row.is_extend_in_batch = true;
  row.local_can_run_tbo = false;
  row.local_forward_mode = qvac_grid::ForwardMode::EXTEND;
  row.can_run_prefill_cuda_graph = true;
  row.prefill_cuda_graph_max_prefix_len = 128;
  row.can_run_draft_cuda_graph = false;
  row.is_health_check = true;
  row.attention_pairs = 1729;
  row.is_shutting_down = true;
  row.drain_state = 8;
  require(row.to_wire() == qvac_grid::MLPSyncBatchRow::Wire{
      17, 3, 0, 1, 0, 1, 1, 128, 0, 1, 1729, 1, 8});
  // Rank algebra uses division, so even extreme sizes cannot overflow a
  // product before invalid-layout checks. No materialized group is needed.
  const ParallelTopology large(std::numeric_limits<std::int64_t>::max());
  require(large.attn_tp_size() == std::numeric_limits<std::int64_t>::max());
  std::cout << "parallel_topology_smoke: PASS\n";
}
template<class T> void emit(const T& values) {
  for (const auto value : values) std::cout << value << ' ';
}
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc == 1) { smoke(); return 0; }
    const std::string mode(argv[1]);
    std::int64_t tp, dp, ep, rank;
    if (mode == "topology") {
      while (std::cin >> tp >> dp >> ep >> rank) {
        const qvac_grid::ParallelTopology x(tp, dp, ep);
        emit(std::array<std::int64_t, 7>{x.attn_tp_size(), x.attn_tp_rank(rank),
             x.attn_dp_rank(rank), x.moe_tp_size(), x.moe_tp_rank(rank),
             x.moe_ep_rank(rank), x.scheduler_leader(x.attn_dp_rank(rank))});
        emit(x.attn_tp_ranks(rank));
        emit(x.moe_tp_ranks(rank));
        emit(x.moe_ep_ranks(rank));
        std::cout << '\n';
      }
    } else if (mode == "sync") {
      while (std::cin >> tp >> dp) {
        const qvac_grid::ParallelTopology x(tp, dp);
        std::vector<qvac_grid::MLPSyncBatchRow::Wire> rows(tp);
        for (auto& row : rows)
          for (auto& value : row)
            if (!(std::cin >> value)) throw std::runtime_error("incomplete sync row");
        const auto info = qvac_grid::MLPSyncBatchInfo::from_gathered(x, rows);
        emit(info.global_num_tokens);
        emit(info.global_num_tokens_for_logprob);
        emit(info.global_attention_pairs);
        emit(std::array<std::int64_t, 8>{info.can_run_decode_cuda_graph,
             info.can_run_draft_cuda_graph, info.can_run_prefill_cuda_graph,
             info.is_extend_in_batch, info.prefill_cuda_graph_max_prefix_len,
             info.any_health_check, info.any_shutting_down, info.need_idle_batch()});
        for (const auto& row : info.tp0_info) emit(row);
        std::cout << '\n';
      }
    } else throw std::runtime_error("unknown probe mode");
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
