// SymmetricAllToAll against NcclGroup::all_to_all_single, one process per
// rank: bit-identical rows for unequal and zero splits, growth of the
// staging buffer, back-to-back exchanges reusing it, and a CUDA graph
// captured and replayed on the serving forward stream with expandable
// allocator segments, as the server runs Engram's all_to_all lookup.
// Usage: qvac_grid_symmetric_all_to_all_process_smoke WORLD. Exits 77
// (skipped) without WORLD GPUs.
#include "qvac_grid/model_executor/multi_device_cuda_graph.h"
#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/model_executor/runtime_options.h"
#include "qvac_grid/distributed/symmetric_all_to_all.h"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>
#include <nccl.h>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

extern char** environ;

namespace {

using qvac_grid::NcclGroup;
using qvac_grid::SymmetricAllToAll;

constexpr std::int64_t kWidth = 768;  // V4.1 Engram: 3 hash columns x 256 per rank

void expect(bool condition, const std::string& what) {
  if (!condition) throw std::runtime_error("symmetric all-to-all check failed: " + what);
}

// Rank `source`'s rows for rank `target`: exact BF16 values every rank can
// rebuild.
at::Tensor rows_for(int source, int target, std::int64_t rows, int salt, int device) {
  const auto index = at::arange(rows * kWidth, at::TensorOptions().dtype(at::kLong));
  return ((index * 29 + source * 131 + target * 17 + salt * 7) % 251 - 125)
      .to(at::kFloat).div(16).to(at::kBFloat16).view({rows, kWidth})
      .to(at::Device(at::kCUDA, device));
}

at::Tensor input_of(int rank, const std::vector<std::int64_t>& splits, int salt, int device) {
  std::vector<at::Tensor> parts;
  for (std::size_t peer = 0; peer < splits.size(); ++peer)
    parts.push_back(rows_for(rank, static_cast<int>(peer), splits[peer], salt, device));
  return at::cat(parts);
}

at::Tensor expected_at(int rank, const std::vector<std::int64_t>& splits, int salt, int device) {
  std::vector<at::Tensor> parts;
  for (std::size_t source = 0; source < splits.size(); ++source)
    parts.push_back(rows_for(static_cast<int>(source), rank, splits[rank], salt, device));
  return at::cat(parts);
}

at::Tensor nccl_exchange(NcclGroup& group, const at::Tensor& input,
                         const std::vector<std::int64_t>& splits) {
  const auto local = splits[group.rank()];
  auto output = at::empty({group.world_size() * local, kWidth}, input.options());
  const std::vector<std::int64_t> output_splits(group.world_size(), local);
  group.all_to_all_single(output, input, output_splits, splits);
  return output;
}

int run_child(int world) {
  const int rank = std::stoi(std::getenv("QVAC_GRID_TP_RANK"));
  const int device = rank;
  const c10::cuda::CUDAGuard guard(device);
  NcclGroup group({device});
  expect(group.process_rank_mode() && group.world_size() == world, "process-rank group");
  SymmetricAllToAll exchange(group);
  exchange.reserve(1);
  const auto first_capacity = exchange.capacity_bytes();

  // Unequal splits, one rank receiving nothing; then a larger exchange that
  // grows the buffer; then back-to-back exchanges reusing it.
  std::vector<std::vector<std::int64_t>> cases;
  {
    std::vector<std::int64_t> splits;
    for (int peer = 0; peer < world; ++peer) splits.push_back(peer == 1 ? 0 : 3 + 5 * peer);
    cases.push_back(splits);
  }
  cases.emplace_back(world, 4096);
  for (int repeat = 0; repeat < 6; ++repeat) {
    std::vector<std::int64_t> splits;
    for (int peer = 0; peer < world; ++peer) splits.push_back(1 + (peer * 7 + repeat * 13) % 97);
    cases.push_back(splits);
  }
  int salt = 0;
  for (const auto& splits : cases) {
    ++salt;
    const auto input = input_of(rank, splits, salt, device);
    const auto symmetric = exchange.exchange(input, splits).clone();
    const auto nccl = nccl_exchange(group, input, splits);
    const auto expected = expected_at(rank, splits, salt, device);
    expect(at::equal(symmetric, nccl), "rows equal NCCL's, case " + std::to_string(salt));
    expect(at::equal(symmetric, expected), "rows equal the senders', case " + std::to_string(salt));
  }
  expect(exchange.capacity_bytes() > first_capacity &&
             exchange.capacity_bytes() >= world * 4096 * kWidth * 2,
         "the buffer grew for the larger exchange");

  // Serving: expandable segments, the forward stream current, then a graph
  // that records the exchange with equal splits (MAX_LEN batches).
  (void)qvac_grid::enable_serving_expandable_cuda_segments();
  qvac_grid::activate_serving_forward_stream(device);
  const std::vector<std::int64_t> equal(world, 48);
  auto input = input_of(rank, equal, 100, device);
  qvac_grid::MultiDeviceCudaGraph graph({device});
  graph.capture([&] { return exchange.exchange(input, equal); }, /*warm_up=*/true);
  for (int iteration = 0; iteration < 4; ++iteration) {
    input.copy_(input_of(rank, equal, 200 + iteration, device));
    graph.replay();
    graph.synchronize();
    expect(at::equal(graph.output(), expected_at(rank, equal, 200 + iteration, device)),
           "graph replay " + std::to_string(iteration));
  }
  expect(c10::cuda::getCurrentCUDAStream(device) == qvac_grid::serving_forward_stream(device),
         "the forward stream stays current");
  c10::cuda::getCurrentCUDAStream(device).synchronize();
  group.barrier();
  group.shutdown();
  if (rank == 0)
    std::cout << "symmetric all-to-all: " << cases.size() << " exchanges and 4 graph replays "
              << "bit-identical to NCCL on " << world << " ranks; staging buffer "
              << exchange.capacity_bytes() << " bytes\n";
  return 0;
}

std::string encode(const ncclUniqueId& id) {
  static const char* digits = "0123456789abcdef";
  std::string result;
  const auto* bytes = reinterpret_cast<const unsigned char*>(&id);
  for (std::size_t index = 0; index < sizeof(id); ++index) {
    result += digits[bytes[index] >> 4];
    result += digits[bytes[index] & 15];
  }
  return result;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 2) throw std::invalid_argument("usage: symmetric_all_to_all_process_smoke WORLD");
    const int world = std::stoi(argv[1]);
    if (std::getenv("QVAC_GRID_TP_RANK")) return run_child(world);
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < world || world < 2) {
      std::cout << "QVAC_GRID_TEST_SKIPPED: needs " << world << " GPUs\n";
      return 77;
    }
    ncclUniqueId id;
    if (ncclGetUniqueId(&id) != ncclSuccess) throw std::runtime_error("ncclGetUniqueId");
    const std::string encoded = encode(id);
    std::vector<pid_t> children;
    for (int rank = 0; rank < world; ++rank) {
      std::vector<std::string> env_strings;
      for (char** entry = environ; *entry; ++entry) env_strings.emplace_back(*entry);
      env_strings.push_back("QVAC_GRID_TP_RANK=" + std::to_string(rank));
      env_strings.push_back("QVAC_GRID_TP_WORLD_SIZE=" + std::to_string(world));
      env_strings.push_back("QVAC_GRID_NCCL_UNIQUE_ID=" + encoded);
      std::vector<char*> envp;
      for (auto& entry : env_strings) envp.push_back(entry.data());
      envp.push_back(nullptr);
      std::vector<char*> child_argv(argv, argv + argc);
      child_argv.push_back(nullptr);
      pid_t pid = -1;
      if (posix_spawn(&pid, "/proc/self/exe", nullptr, nullptr, child_argv.data(),
                      envp.data()) != 0)
        throw std::runtime_error("posix_spawn failed");
      children.push_back(pid);
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::minutes(10);
    int result = 0;
    std::size_t remaining = children.size();
    while (remaining > 0) {
      for (pid_t& pid : children) {
        if (pid < 0) continue;
        int status = 0;
        const pid_t done = waitpid(pid, &status, WNOHANG);
        if (done == 0) continue;
        if (done < 0 || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
          std::cerr << "rank process " << pid << " failed\n";
          result = 1;
          for (pid_t other : children)
            if (other > 0 && other != pid) kill(other, SIGKILL);
        }
        pid = -1;
        --remaining;
      }
      if (result != 0) break;
      if (std::chrono::steady_clock::now() > deadline) {
        for (pid_t pid : children)
          if (pid > 0) kill(pid, SIGKILL);
        throw std::runtime_error("rank processes timed out");
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    for (pid_t pid : children)
      if (pid > 0) waitpid(pid, nullptr, 0);
    std::cout << (result == 0 ? "symmetric_all_to_all_process_smoke: passed"
                              : "symmetric_all_to_all_process_smoke: FAILED")
              << " (world " << world << ")\n";
    return result;
  } catch (const std::exception& error) {
    std::cerr << "symmetric_all_to_all_process_smoke: " << error.what() << '\n';
    return 1;
  }
}
