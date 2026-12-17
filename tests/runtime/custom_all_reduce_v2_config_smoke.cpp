// CustomAllReduceV2 dispatch and sizing against SGLang's tuned values, and
// the FlashInfer workspace preflight sizes. CPU only: reads the SM10x
// custom_all_reduce_v2 table (target sm103) that the build generates with
// tools/aot/custom_all_reduce_v2_config.py.

#include "qvac_grid/distributed/collective_topology.h"
#include "qvac_grid/distributed/custom_all_reduce_v2.h"

#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {

constexpr std::int64_t KB = 1024, MB = 1024 * 1024;

void expect(bool condition, const std::string& what) {
  if (!condition) throw std::runtime_error("check failed: " + what);
}

qvac_grid::json::Value read_table() {
  std::ifstream input(QVAC_GRID_CUSTOM_ALL_REDUCE_V2_TABLE);
  if (!input) throw std::runtime_error("cannot read " QVAC_GRID_CUSTOM_ALL_REDUCE_V2_TABLE);
  std::stringstream text;
  text << input.rdbuf();
  return qvac_grid::json::Parser(text.str()).parse();
}

using qvac_grid::CustomAllReduceV2Algo;

void expect_pick(const qvac_grid::CustomAllReduceV2Config& config, std::int64_t nbytes,
                 bool graph, std::optional<CustomAllReduceV2Algo> algo, bool use_graph = false,
                 bool multicast = false) {
  const auto choice = qvac_grid::custom_all_reduce_v2_pick(config, nbytes, graph);
  const std::string label = std::to_string(nbytes) + (graph ? " graph" : " eager");
  expect(choice.has_value() == algo.has_value(), label + " NCCL fallback");
  if (!algo) return;
  expect(choice->algo == *algo, label + " algorithm");
  expect(choice->use_graph == use_graph, label + " graph mode");
  expect(choice->use_multicast == multicast, label + " multicast");
}

}  // namespace

int main() {
  try {
    // B300: 148 SMs. The SM10x table covers SM10.0-10.6.
    const auto table = read_table();
    expect(table.at("workspace_abi").string() == "shared_epoch_v1", "pinned shared-epoch communicator ABI");
    const auto configs = qvac_grid::custom_all_reduce_v2_configs(table, 148);
    auto push_only = configs.at(2);
    push_only.graph = {1024, 0, 0, 0, 0, 0};
    push_only.eager = push_only.graph;
    const auto shared_push = qvac_grid::custom_all_reduce_v2_layout(push_only, 2);
    expect(shared_push.max_pull_size == 0 && shared_push.total_bytes == 4096 + 148 * 128,
           "shared-epoch semaphores exist without pull staging");
    // Any other communicator ABI, or none, is rejected.
    for (const char* abi : {"per_block_v1", "unknown", ""}) {
      auto other = table.object();
      if (*abi) other["workspace_abi"] = qvac_grid::json::Value(std::string(abi));
      else other.erase("workspace_abi");
      bool rejected = false;
      try { (void)qvac_grid::custom_all_reduce_v2_configs(qvac_grid::json::Value(other), 148); }
      catch (const std::runtime_error&) { rejected = true; }
      expect(rejected, std::string("communicator ABI '") + abi + "' rejected");
    }
    for (const std::int64_t world : {2, 3, 4, 5, 6, 7, 8, 16})
      expect(configs.contains(world), "world size " + std::to_string(world));
    expect(!configs.contains(9), "unsupported world size 9");

    const auto& two = configs.at(2);
    expect(two.graph.one_shot_push_threshold == 8 * MB && two.graph.one_shot_pull_threshold == 32 * MB &&
               two.graph.two_shot_pull_threshold == 128 * MB,
           "world 2 graph thresholds");
    expect(two.eager.one_shot_push_threshold == 16 * MB && two.eager.one_shot_pull_threshold == 128 * MB,
           "world 2 eager thresholds");
    expect(two.num_push_blocks == 148 && two.num_pull_blocks == 148 && !two.num_mc_blocks,
           "world 2 blocks");
    expect(two.graph.two_shot_push_threshold == 0 && two.eager.two_shot_push_threshold == 0,
           "world 2 has no 2shot_push");
    const auto& eight = configs.at(8);
    expect(eight.num_pull_blocks == 96 && eight.num_mc_blocks == 32, "world 8 blocks");
    expect(eight.graph.mc_min_bytes == 8 * MB && eight.graph.mc_max_bytes == 128 * MB,
           "world 8 graph multicast range");
    expect(eight.graph.one_shot_push_threshold == 256 * KB &&
               eight.graph.two_shot_push_threshold == 8 * MB &&
               eight.eager.two_shot_push_threshold == 8 * MB,
           "world 8 2shot_push thresholds");

    // TP2 on B300 allocates 80.02 MB of symmetric memory.
    const auto layout = qvac_grid::custom_all_reduce_v2_layout(two, 2);
    expect(layout.max_push_size == 16 * MB && layout.max_pull_size == 16 * MB, "world 2 workspace caps");
    expect(layout.push_bytes == 64 * MB && layout.pull_offset == 64 * MB &&
               layout.semaphore_offset == 80 * MB && layout.total_bytes == 80 * MB + 148 * 128,
           "world 2 layout");
    const auto& clipped = layout.config;
    expect(clipped.graph.one_shot_push_threshold == 8 * MB &&
               clipped.graph.one_shot_pull_threshold == 16 * MB &&
               clipped.graph.two_shot_pull_threshold == 16 * MB,
           "world 2 clipped graph thresholds");
    expect(clipped.eager.one_shot_push_threshold == 16 * MB &&
               clipped.eager.two_shot_pull_threshold == 16 * MB,
           "world 2 clipped eager thresholds");

    // Algorithm choice on the clipped TP2 config.
    expect_pick(clipped, 16, false, CustomAllReduceV2Algo::OneShotPush);
    expect_pick(clipped, 16 * MB, false, CustomAllReduceV2Algo::OneShotPush);
    expect_pick(clipped, 16 * MB + 16, false, std::nullopt);
    expect_pick(clipped, 8 * MB, true, CustomAllReduceV2Algo::OneShotPush);
    expect_pick(clipped, 8 * MB + 16, true, CustomAllReduceV2Algo::OneShotPull, true);
    expect_pick(clipped, 16 * MB + 16, true, std::nullopt);

    // World 8: 2shot_push (8 MiB) sizes the push slots, 32 * ceil(8 MiB / (16 * 8))
    // = 2 MiB, and precedes 1shot_pull; the mc range precedes plain two-shot.
    expect(qvac_grid::custom_all_reduce_v2_two_shot_push_slot_bytes(8 * MB, 8) == 2 * MB &&
               qvac_grid::custom_all_reduce_v2_two_shot_push_max_bytes(2 * MB, 8) == 8 * MB,
           "2shot_push slot sizing");
    auto eight_layout = qvac_grid::custom_all_reduce_v2_layout(eight, 8);
    expect(eight_layout.max_push_size == 2 * MB && eight_layout.max_pull_size == 16 * MB,
           "world 8 workspace caps");
    expect(eight_layout.config.graph.two_shot_push_threshold == 8 * MB,
           "world 8 clipped 2shot_push threshold");
    expect_pick(eight_layout.config, 128 * KB, true, CustomAllReduceV2Algo::OneShotPush);
    expect_pick(eight_layout.config, 512 * KB, true, CustomAllReduceV2Algo::TwoShotPush);
    expect_pick(eight_layout.config, 8 * MB, true, CustomAllReduceV2Algo::TwoShotPush);
    expect_pick(eight_layout.config, 9 * MB, true, CustomAllReduceV2Algo::TwoShotPull, false, true);
    expect_pick(eight_layout.config, 1 * MB, false, CustomAllReduceV2Algo::TwoShotPush);
    expect_pick(eight_layout.config, 9 * MB, false, CustomAllReduceV2Algo::TwoShotPull, false, true);
    expect_pick(eight_layout.config, 16 * MB + 16, false, std::nullopt);
    // Both contexts take every size up to the clipped 16 MiB.
    expect(qvac_grid::custom_all_reduce_v2_size_invariant_bytes(eight_layout.config) == 16 * MB,
           "world 8 size-invariant bytes");
    eight_layout.config.num_mc_blocks.reset();  // has_multicast false
    expect_pick(eight_layout.config, 9 * MB, true, CustomAllReduceV2Algo::TwoShotPull, true);
    expect_pick(eight_layout.config, 9 * MB, false, CustomAllReduceV2Algo::TwoShotPull);

    // custom_all_reduce_v2_size_invariant_bytes: the smaller context's
    // accepted prefix; a multicast range extends it only when contiguous.
    {
      qvac_grid::CustomAllReduceV2Config sm90_tp4;  // SM90 table, world 4
      sm90_tp4.graph = {384 * KB, 384 * KB, 128 * MB, 0, 0, 0};
      sm90_tp4.eager = {896 * KB, 896 * KB, 32 * MB, 0, 32 * MB, 0};
      sm90_tp4.num_mc_blocks = 32;
      expect(qvac_grid::custom_all_reduce_v2_size_invariant_bytes(sm90_tp4) == 32 * MB,
             "TP4 size-invariant bytes before the workspace clip");
      const auto tp4 = qvac_grid::custom_all_reduce_v2_layout(sm90_tp4, 4);
      expect(qvac_grid::custom_all_reduce_v2_size_invariant_bytes(tp4.config) == 16 * MB,
             "TP4 size-invariant bytes after the workspace clip");
      expect_pick(tp4.config, 16 * MB + 16, false, std::nullopt);
      expect_pick(tp4.config, 16 * MB + 16, true, std::nullopt);
      qvac_grid::CustomAllReduceV2Config gap;
      gap.graph = {1 * MB, 1 * MB, 0, 8 * MB, 128 * MB, 0};
      gap.eager = gap.graph;
      gap.num_mc_blocks = 16;
      expect(qvac_grid::custom_all_reduce_v2_size_invariant_bytes(gap) == 1 * MB,
             "multicast range after a gap");
      gap.graph.mc_min_bytes = gap.eager.mc_min_bytes = 0;
      expect(qvac_grid::custom_all_reduce_v2_size_invariant_bytes(gap) == 128 * MB,
             "contiguous multicast range");
      gap.num_mc_blocks.reset();
      expect(qvac_grid::custom_all_reduce_v2_size_invariant_bytes(gap) == 1 * MB,
             "multicast range without multicast");
    }

    // SM count dependence: min(192, num_sm) style caps resolve per device.
    const auto small = qvac_grid::custom_all_reduce_v2_configs(read_table(), 20);
    expect(small.at(2).num_push_blocks == 20 && small.at(2).num_pull_blocks == 20 &&
               small.at(4).num_pull_blocks == 96,
           "SM-count block counts");

    // FlashInfer TRT-LLM workspace allocation sizes before granularity
    // rounding: TP2, FUSE_ALLREDUCE_MAX_BATCH_SIZE tokens, hidden 5120, bf16.
    const auto buffers = qvac_grid::flashinfer_trtllm_workspace_buffer_sizes(
        2, qvac_grid::kFuseAllreduceMaxBatchSize, 5120, 2);
    expect(buffers[0] == 40 * MB && buffers[1] == 2 * MB && buffers[2] == 120 * MB,
           "FlashInfer workspace buffer sizes");
    // The Lamport size caps at 2 GiB - 2 MiB before tripling.
    const auto capped = qvac_grid::flashinfer_trtllm_workspace_buffer_sizes(8, 65536, 8192, 2);
    expect(capped[2] == 3 * (2048 * MB - 2 * MB), "FlashInfer Lamport cap");
    std::cout << "status=pass\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
