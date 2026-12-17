#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/distributed/parallel_state.h"
#include "qvac_grid/distributed/parallel_topology.h"
#include "qvac_grid/managers/scheduler_components/dp_attn.h"
#include "mlp_sync_rows.h"

#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>

#include <cstring>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include "dp_attention_rows.h"
#include "dp_boundary_replay.h"
#include "dp_logits_replay.h"
#include "dp_linear_replay.h"
#include "dp_runner_replay.h"

namespace {
void require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}
std::string encode(const ncclUniqueId& id) {
  constexpr char hex[] = "0123456789abcdef";
  std::string result;
  for (const auto byte : id.internal) {
    const auto value = static_cast<unsigned char>(byte);
    result += hex[value >> 4];
    result += hex[value & 15];
  }
  return result;
}
ncclUniqueId decode(const std::string& text) {
  ncclUniqueId id{};
  require(text.size() == sizeof(id) * 2, "invalid bootstrap ID length");
  for (std::size_t i = 0; i < sizeof(id); ++i) {
    const auto part = text.substr(i * 2, 2);
    require(part.find_first_not_of("0123456789abcdef") == std::string::npos,
            "invalid bootstrap ID");
    id.internal[i] = static_cast<char>(std::stoi(part, nullptr, 16));
  }
  return id;
}
void cpu_checks() {
  using qvac_grid::NcclGroup;
  using qvac_grid::ParallelTopology;
  const auto rejects = [](const std::function<void()>& operation) {
    try { operation(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("invalid process group accepted");
  };
  const ncclUniqueId id{};
  rejects([&] { (void)NcclGroup::create_process_group(-1, 0, 1, id); });
  rejects([&] { (void)NcclGroup::create_process_group(0, -1, 1, id); });
  rejects([&] { (void)NcclGroup::create_process_group(0, 1, 1, id); });
  rejects([&] { (void)NcclGroup::create_process_group(0, 0, 0, id); });
  auto group = NcclGroup::create_process_group(0, 0, 1, id);
  require(group->single_rank_mode(), "singleton unexpectedly needs NCCL");
  require(!NcclGroup::create_process_group(0, 0, 1, id, NcclGroup::Connect::kFirstUse)
               ->nccl_connect_pending(),
          "a singleton has no communicator to connect");
  {
    qvac_grid::LinearOptions options;
    options.params_dtype = at::kFloat;
    options.tp_group = {0, 1, group};
    qvac_grid::ColumnParallelLinear column(4, 8, options, true);
    qvac_grid::RowParallelLinear row(4, 8, options);
    require(column.tp_group().communicator == group && row.tp_group().communicator == group,
            "linear did not retain its resolved group");
    column.param("weight").data.fill_(1);
    column.param("bias").data.zero_();
    require(column.forward(at::ones({2, 4})).eq(4).all().item<bool>(),
            "singleton linear should not need distributed initialization");
    options.tp_group = {0, 2, group};
    rejects([&] { qvac_grid::ColumnParallelLinear wrong(4, 8, options, true); });
    rejects([&] { qvac_grid::RowParallelLinear wrong(4, 8, options); });
    options.tp_group = {1, 2, group};
    rejects([&] { qvac_grid::ColumnParallelLinear wrong(4, 8, options); });
  }
  require(qvac_grid::create_attention_tp_group(group, ParallelTopology(1)) == group,
          "feature-off group was not reused");
  rejects([&] { (void)qvac_grid::create_attention_tp_group(group, ParallelTopology(2)); });
  rejects([&] { (void)qvac_grid::create_attention_tp_group(nullptr, ParallelTopology(1)); });
  // Only a process-rank subgroup gathers through a parent holding its rank.
  rejects([&] { group->gather_bytes_through_parent(group, {0}); });
  rejects([&] { group->gather_bytes_through_parent(nullptr, {0}); });
  group->shutdown();
  group->shutdown();
  std::cout << "PASS: CPU-only subgroup validation and identity lifetime\n";
}
void check_values(const std::shared_ptr<qvac_grid::NcclGroup>& group,
                  const qvac_grid::ParallelTopology& topology, int rank) {
  const auto members = topology.attn_tp_ranks(rank);
  const auto options = at::TensorOptions().device(at::kCUDA, rank).dtype(at::kFloat);
  double sum = 0;
  for (auto r : members) sum += r + 1;
  std::vector<at::Tensor> work{at::full({16}, rank + 1, options)};
  group->all_reduce_sum(work);
  require(work[0].eq(sum).all().item<bool>(), "cross-shard all-reduce");
  auto gathered = group->all_gather(at::full({1}, rank, options)).cpu();
  for (std::int64_t r = 0; r < group->world_size(); ++r)
    require(gathered[r].item<float>() == members[r], "incorrect subgroup all-gather order");
  for (std::int64_t source = 0; source < group->world_size(); ++source) {
    auto broadcast = at::full({8}, rank, options);
    group->broadcast(broadcast, source);
    require(broadcast.eq(members[source]).all().item<bool>(), "incorrect subgroup broadcast source");
  }
  const auto stream = c10::cuda::getStreamFromPool(false, rank);
  const c10::cuda::CUDAStreamGuard guard(stream);
  at::Tensor input = at::full({16}, rank + 1, options);
  at::Tensor output;
  at::cuda::CUDAGraph graph;
  stream.synchronize();
  graph.capture_begin();
  std::vector<at::Tensor> capture{input.clone()};
  group->all_reduce_sum(capture);
  output = capture.front();
  graph.capture_end();
  for (int step = 0; step < 3; ++step) {
    input.fill_(rank + 1 + step);
    graph.replay();
    stream.synchronize();
    require(output.eq(sum + step * group->world_size()).all().item<bool>(),
            "incorrect subgroup CUDA graph replay");
  }
}
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc == 2 && std::string(argv[1]) == "--cpu") {
      cpu_checks();
      return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--id") {
      ncclUniqueId id{};
      require(ncclGetUniqueId(&id) == ncclSuccess, "ncclGetUniqueId failed");
      // ncclGetUniqueId owns a bootstrap listener in this process. Keep it
      // alive until the fixture closes stdin after all ranks have exited.
      std::cout << encode(id) << std::endl;
      std::cin.get();
      return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--devices") {
      int count = 0;
      if (cudaGetDeviceCount(&count) != cudaSuccess) count = 0;
      std::cout << count << '\n';
      return 0;
    }
    const bool rows = argc == 5 && std::string(argv[4]) == "--dp-rows";
    const bool logits = argc == 5 && std::string(argv[4]) == "--dp-logits";
    const bool linears = argc == 5 && std::string(argv[4]) == "--dp-linears";
    const bool boundary = argc == 5 && std::string(argv[4]) == "--dp-boundary";
    const bool runner = argc == 6 && std::string(argv[4]) == "--dp-runner";
    require(argc == 4 || rows || logits || linears || boundary || runner, "expected rank, TP size and bootstrap ID");
    const int rank = std::stoi(argv[1]), world = std::stoi(argv[2]);
    const c10::cuda::CUDAGuard guard(rank);
    if (runner) {
      dp_runner_test::run(rank, world, std::stoi(argv[5]), argv[3], check_values);
      std::cout << "PASS runner rank=" << rank << " world=" << world << " dp=" << argv[5] << '\n';
      return 0;
    }
    auto tp = qvac_grid::NcclGroup::create_process_group(rank, rank, world, decode(argv[3]));
    tp->warmup_nccl();
    std::unique_ptr<qvac_grid::PackageKernels> kernels;
    if (rows || logits || boundary) {
      const auto root = std::filesystem::path(std::getenv("QVAC_GRID_TEST_DP_PACKAGE"));
      auto package = std::make_shared<qvac_grid::AotKernelPackage>(
          qvac_grid::KernelManifest::from_file(root / "manifest.json"), root);
      kernels = std::make_unique<qvac_grid::PackageKernels>(package, rank);
    }
    auto mlp_exchange = qvac_grid::make_mlp_sync_device_exchange(tp);
    for (int repeat = 0; repeat < 2; ++repeat) {
      for (int dp = 1; dp <= world; ++dp) {
        if (world % dp) continue;
        const qvac_grid::ParallelTopology topology(world, dp);
        for (int round = 0; round < 16; ++round) {
          const auto info = qvac_grid::MLPSyncBatchInfo::synchronize(
              topology, mlp_sync_test::row(rank, round), mlp_exchange);
          mlp_sync_test::check(info, topology, rank, round);
        }
        auto attention = qvac_grid::create_attention_tp_group(tp, topology);
        require((attention == tp) == (dp == 1), "DP-off must alias the existing TP group");
        require(attention->rank() == topology.attn_tp_rank(rank), "wrong attention rank");
        require(attention->world_size() == topology.attn_tp_size(), "wrong attention width");
        if (attention != tp && attention->world_size() > 1) {
          // The subgroup's handles are exchanged on its CPU group: until its
          // own warmup, byte gathers ride the warm parent, in subgroup order.
          require(attention->nccl_connect_pending() && !attention->nccl_warmed_up(),
                  "derived subgroup connected before first use");
          const auto members = topology.attn_tp_ranks(rank);
          const auto row = [&](std::int64_t member) {
            return std::vector<std::uint8_t>{static_cast<std::uint8_t>(member),
                                             static_cast<std::uint8_t>(dp)};
          };
          for (const bool warm : {false, true}) {
            if (warm) attention->warmup_nccl();
            const auto bytes = attention->all_gather_bytes(row(rank));
            require(bytes.size() == members.size(), "subgroup byte gather width");
            for (std::size_t r = 0; r < members.size(); ++r)
              require(bytes[r] == row(members[r]), "subgroup byte gather order");
          }
          require(attention->nccl_warmed_up() && !attention->nccl_connect_pending(),
                  "derived subgroup did not connect");
        }
        attention->warmup_nccl();
        if (boundary) check_dp_boundary(tp, attention, topology, *kernels);
        else if (linears) check_dp_linears(tp, attention, topology);
        else if (logits) {
          check_dp_logits(tp, attention, topology, *kernels);
          check_attention_local_vocab(tp, attention, topology, *kernels);
        }
        else if (rows) check_dp_rows(tp, attention, topology, *kernels);
        else check_values(attention, topology, rank);
        // Parent remains independently usable while every subgroup exists.
        tp->barrier();
        if (attention != tp) attention->shutdown();
        attention.reset();
        tp->barrier();
      }
    }
    tp->shutdown();
    std::cout << "PASS rank=" << rank << " world=" << world << '\n';
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "attention TP group: " << e.what() << '\n';
    return 1;
  }
}
