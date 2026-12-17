// Adaptive expert layout switches over peer-mapped slabs, one process per
// rank, at the V4.1 Flash expert geometry (hidden 5,120, MoE intermediate
// 2,304, 384 experts): ExpertLayoutStorage with a SymmetricBarrier against
// the same storage on NCCL all_to_all_single, after construction and after
// each switch, every field bit-identical; and reshard_fp4_experts through
// its call-local SymmetricAllToAll against NCCL. Prints both switches' time
// per direction on rank 0.
// Usage: qvac_grid_expert_layout_peer_process_smoke WORLD. Exits 77
// (skipped) without WORLD GPUs.
#include "qvac_grid/layers/moe/expert_layout_storage.h"
#include "qvac_grid/layers/moe/humming_packed_reshard.h"
#include "qvac_grid/layers/moe/humming_tp_channels.h"
#include "qvac_grid/layers/moe/mxfp4_expert_reshard.h"
#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/distributed/symmetric_all_to_all.h"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAEvent.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>
#include <nccl.h>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

extern char** environ;

namespace {

using qvac_grid::ExpertLayoutStorage;
using qvac_grid::NcclGroup;
using qvac_grid::humming_tp_rank_width;

constexpr std::int64_t kHidden = 5120;
constexpr std::int64_t kIntermediate = 2304;
constexpr std::int64_t kExperts = 384;
constexpr int kSwitches = 3;

void expect(bool condition, const std::string& what) {
  if (!condition) throw std::runtime_error("expert layout peer check failed: " + what);
}

at::Tensor random_words(at::IntArrayRef sizes, int device) {
  return at::randint(std::numeric_limits<std::int32_t>::min(), std::numeric_limits<std::int32_t>::max(),
                     sizes, at::TensorOptions().dtype(at::kInt).device(at::kCUDA, device));
}

at::Tensor random_bytes(at::IntArrayRef sizes, int device) {
  return at::randint(0, 256, sizes, at::TensorOptions().dtype(at::kByte).device(at::kCUDA, device));
}

// Humming packed-K tensors (humming_packed_reshard.h): [experts, K pairs,
// N tiles x 128 words]. EP holds this rank's experts at full width; TP every
// expert at the rank's channel band, padded to whole 128-channel groups.
struct Geometry {
  std::int64_t world, rank, local_experts;
  std::int64_t rotation() const { return 3 % world; }
  std::int64_t padded(std::int64_t peer) const {
    const auto width = kIntermediate / world;
    return (humming_tp_rank_width(width, world, (peer + world - rotation()) % world) + 127) / 128 * 128;
  }
  std::vector<std::int64_t> ep(bool gate) const {
    return gate ? std::vector<std::int64_t>{local_experts, kHidden / 64, 2 * kIntermediate / 16 * 128}
                : std::vector<std::int64_t>{local_experts, kIntermediate / 64, kHidden / 16 * 128};
  }
  std::vector<std::int64_t> tp(bool gate, std::int64_t peer) const {
    const auto n = padded(peer);
    return gate ? std::vector<std::int64_t>{kExperts, kHidden / 64, 2 * n / 16 * 128}
                : std::vector<std::int64_t>{kExperts, n / 64, kHidden / 16 * 128};
  }
};

double elapsed_ms(const std::function<void()>& run, int device) {
  auto stream = c10::cuda::getCurrentCUDAStream(device);
  at::cuda::CUDAEvent start(cudaEventDefault), stop(cudaEventDefault);
  start.record(stream);
  run();
  stop.record(stream);
  stop.synchronize();
  return start.elapsed_time(stop);
}

int run_child(int world) {
  const int rank = std::stoi(std::getenv("QVAC_GRID_TP_RANK"));
  const int device = rank;
  const c10::cuda::CUDAGuard guard(device);
  NcclGroup group({device});
  expect(group.process_rank_mode() && group.world_size() == world, "process-rank group");
  auto barrier = std::make_shared<qvac_grid::SymmetricBarrier>(group);
  at::manual_seed(1000 + rank);
  const Geometry geometry{world, rank, kExperts / world};

  // The load-time reshard: MXFP4 checkpoint bytes [experts, N, K / 2] and
  // their scales, through NCCL and through the call-local symmetric exchange.
  {
    const auto e = geometry.local_experts;
    qvac_grid::Mxfp4MoeWeights loaded{random_bytes({e, 2 * kIntermediate, kHidden / 2}, device),
                                      random_bytes({e, kHidden, kIntermediate / 2}, device),
                                      random_bytes({e, 2 * kIntermediate, kHidden / 32}, device),
                                      random_bytes({e, kHidden, kIntermediate / 32}, device)};
    const auto nccl = qvac_grid::reshard_fp4_experts(loaded, group, geometry.rotation(), false);
    const auto symmetric = qvac_grid::reshard_fp4_experts(loaded, group, geometry.rotation(), true);
    expect(nccl.w13.equal(symmetric.w13) && nccl.w2.equal(symmetric.w2) &&
               nccl.s13.equal(symmetric.s13) && nccl.s2.equal(symmetric.s2),
           "reshard_fp4_experts through symmetric memory equals NCCL");
  }

  // Each rank's EP fields and the TP fields the NCCL exchange derives from
  // them, so both storages start from consistent layouts.
  std::vector<std::array<std::int64_t, 2>> shapes(world);
  ExpertLayoutStorage::Weights ep, tp;
  for (int field = 0; field < 2; ++field) {
    const bool gate = field == 0;
    ep[field] = random_words(geometry.ep(gate), device);
    for (std::int64_t peer = 0; peer < world; ++peer) {
      const auto shape = geometry.tp(gate, peer);
      shapes[peer] = {shape[1], shape[2]};
    }
    const auto template_tp = at::empty(geometry.tp(gate, rank), ep[field].options());
    qvac_grid::HummingPackedReshard map(ep[field], template_tp, kIntermediate, gate, rank, geometry.rotation(), shapes);
    tp[field] = map.convert(ep[field], true, [&](at::Tensor& recv, const at::Tensor& send,
                                                  const auto& recv_counts, const auto& send_counts) {
      group.all_to_all_single(recv, send, recv_counts, send_counts);
    });
  }
  // Scales live in each layout's host image; any bytes do.
  ep[2] = random_bytes({geometry.local_experts, 2 * kIntermediate, kHidden / 32}, device);
  ep[3] = random_bytes({geometry.local_experts, kHidden, kIntermediate / 32}, device);
  tp[2] = random_bytes({kExperts, 2 * geometry.padded(rank), kHidden / 32}, device);
  tp[3] = random_bytes({kExperts, kHidden, geometry.padded(rank) / 32}, device);

  auto clone = [](const ExpertLayoutStorage::Weights& weights) {
    ExpertLayoutStorage::Weights copy;
    for (std::size_t i = 0; i < weights.size(); ++i) copy[i] = weights[i].clone();
    return copy;
  };
  // The storages rebind these tensors to their slabs' views.
  auto nccl_ep = clone(ep), nccl_tp = clone(tp), peer_ep = clone(ep), peer_tp = clone(tp);
  auto nccl = std::make_shared<ExpertLayoutStorage>(nccl_ep, nccl_tp, group, kIntermediate, geometry.rotation());
  auto peer = std::make_shared<ExpertLayoutStorage>(peer_ep, peer_tp, group, kIntermediate, geometry.rotation(), barrier);
  auto same = [&](const ExpertLayoutStorage::Weights& a, const ExpertLayoutStorage::Weights& b,
                  const ExpertLayoutStorage::Weights& expected, const std::string& what) {
    c10::cuda::getCurrentCUDAStream(device).synchronize();
    for (int field = 0; field < 4; ++field)
      expect(a[field].equal(b[field]) && a[field].equal(expected[field]),
             what + ", field " + std::to_string(field));
  };
  same(nccl_ep, peer_ep, ep, "EP after construction");

  double nccl_to_tp = 0, nccl_to_ep = 0, peer_to_tp = 0, peer_to_ep = 0;
  for (int iteration = 0; iteration < kSwitches; ++iteration) {
    const auto a = elapsed_ms([&] { nccl->select(true); }, device);
    const auto b = elapsed_ms([&] { peer->select(true); }, device);
    same(nccl_tp, peer_tp, tp, "TP after switch " + std::to_string(iteration));
    const auto c = elapsed_ms([&] { nccl->select(false); }, device);
    const auto d = elapsed_ms([&] { peer->select(false); }, device);
    same(nccl_ep, peer_ep, ep, "EP after switch " + std::to_string(iteration));
    if (iteration > 0) { nccl_to_tp += a; peer_to_tp += b; nccl_to_ep += c; peer_to_ep += d; }
  }
  c10::cuda::getCurrentCUDAStream(device).synchronize();
  group.barrier();
  if (rank == 0) {
    const auto timed = kSwitches - 1;
    const auto bytes = static_cast<double>(tp[0].nbytes() + tp[1].nbytes());
    auto report = [&](const char* name, double ms) {
      std::cout << "  " << name << ": " << std::fixed << std::setprecision(3) << ms / timed
                << " ms per layer, " << std::setprecision(1) << bytes / (ms / timed) / 1e6
                << " GB/s of rank-0 TP words\n";
    };
    std::cout << "expert layout switches bit-identical to NCCL on " << world << " ranks\n";
    report("NCCL to TP", nccl_to_tp);
    report("peer to TP", peer_to_tp);
    report("NCCL to EP", nccl_to_ep);
    report("peer to EP", peer_to_ep);
  }
  peer.reset();
  nccl.reset();
  barrier.reset();
  group.barrier();
  group.shutdown();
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
    if (argc != 2) throw std::invalid_argument("usage: expert_layout_peer_process_smoke WORLD");
    const int world = std::stoi(argv[1]);
    if (std::getenv("QVAC_GRID_TP_RANK")) return run_child(world);
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < world || world < 2 ||
        kExperts % world || (kIntermediate / world) % 32) {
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
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::minutes(15);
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
    std::cout << (result == 0 ? "expert_layout_peer_process_smoke: passed"
                              : "expert_layout_peer_process_smoke: FAILED")
              << " (world " << world << ")\n";
    return result;
  } catch (const std::exception& error) {
    std::cerr << "expert_layout_peer_process_smoke: " << error.what() << '\n';
    return 1;
  }
}
