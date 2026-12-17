// FlashInfer's TRT-LLM all-reduce on a two-rank group, one rank per process
// as the rank workers run it: captured replays, eager bridges, the fused
// all-reduce + residual add + RMSNorm, and the module selection rules.
//
// usage: qvac_grid_optimized_collectives_smoke QWEN3_5_KERNEL_MANIFEST
// The parent launches the two rank processes and generates one NCCL unique ID
// per group; each rank uses CUDA device `rank`.
#include "launch_test_ranks.h"

#include "qvac_grid/distributed/flashinfer_allreduce.h"
#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/kernels/aot_kernel_package.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/model_executor/multi_device_cuda_graph.h"

#include <c10/cuda/CUDAGuard.h>
#include <torch/cuda.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

// The groups each rank builds, in order, after the launcher's TP group.
constexpr const char* kGroupIds = "QVAC_GRID_OPTIMIZED_COLLECTIVES_IDS";
enum GroupId { kControl, kBridges, kDisabled, kUnconfigured, kGroupCount };

std::string hex_unique_id() {
  ncclUniqueId id{};
  if (ncclGetUniqueId(&id) != ncclSuccess) throw std::runtime_error("ncclGetUniqueId failed");
  std::string encoded;
  for (std::size_t i = 0; i < sizeof(id); ++i) {
    const auto byte = reinterpret_cast<const unsigned char*>(&id)[i];
    encoded += "0123456789abcdef"[byte >> 4];
    encoded += "0123456789abcdef"[byte & 15];
  }
  return encoded;
}

// An NcclGroup from the TP environment, connected with the parent's ID for
// `group`.
std::shared_ptr<qvac_grid::NcclGroup> make_group(
    GroupId group, int device, std::string module = {},
    std::shared_ptr<qvac_grid::FlashinferAllreduceRendezvous> rendezvous = nullptr,
    std::int64_t max_tokens = 128, std::int64_t hidden = 0, bool disable = false) {
  const std::string ids = std::getenv(kGroupIds);
  const std::size_t width = sizeof(ncclUniqueId) * 2;
  if (ids.size() != width * kGroupCount) throw std::runtime_error("missing group IDs");
  if (::setenv("QVAC_GRID_NCCL_UNIQUE_ID", ids.substr(width * group, width).c_str(), 1))
    throw std::runtime_error("setenv failed");
  return std::make_shared<qvac_grid::NcclGroup>(std::vector<int>{device}, std::move(module),
                                                std::move(rendezvous), max_tokens, hidden,
                                                disable);
}

// Every rank's byte string, in rank order; lengths may differ.
std::vector<std::vector<std::uint8_t>> gather(qvac_grid::NcclGroup& control,
                                              std::vector<std::uint8_t> bytes) {
  const std::uint64_t size = bytes.size();
  std::vector<std::uint8_t> encoded(sizeof(size));
  std::memcpy(encoded.data(), &size, sizeof(size));
  std::uint64_t longest = 0;
  std::vector<std::uint64_t> sizes;
  for (const auto& peer : control.all_gather_bytes(encoded)) {
    std::uint64_t peer_size = 0;
    std::memcpy(&peer_size, peer.data(), sizeof(peer_size));
    sizes.push_back(peer_size);
    longest = std::max(longest, peer_size);
  }
  bytes.resize(longest);
  auto gathered = control.all_gather_bytes(bytes);
  for (std::size_t rank = 0; rank < gathered.size(); ++rank) gathered[rank].resize(sizes[rank]);
  return gathered;
}

class Writer {
 public:
  template <typename T> void put(T value) {
    const std::size_t offset = data.size();
    data.resize(offset + sizeof(T));
    std::memcpy(data.data() + offset, &value, sizeof(T));
  }
  void put_bytes(const void* bytes, std::size_t size) {
    put<std::uint64_t>(size);
    const auto* begin = static_cast<const std::uint8_t*>(bytes);
    data.insert(data.end(), begin, begin + size);
  }
  std::vector<std::uint8_t> data;
};

class Reader {
 public:
  explicit Reader(const std::vector<std::uint8_t>& data) : data_(data) {}
  template <typename T> T get() {
    T value{};
    take(&value, sizeof(T));
    return value;
  }
  void take(void* out, std::size_t size) {
    if (offset_ + size > data_.size()) throw std::runtime_error("truncated rendezvous message");
    std::memcpy(out, data_.data() + offset_, size);
    offset_ += size;
  }
 private:
  const std::vector<std::uint8_t>& data_;
  std::size_t offset_ = 0;
};

std::vector<std::uint8_t> encode(const qvac_grid::FlashinferAllreduceIpcHandles& value) {
  Writer out;
  out.put(value.rank);
  out.put(value.world_size);
  out.put(value.max_tokens);
  out.put(value.hidden_size);
  for (const auto size : value.allocation_sizes) out.put(size);
  out.put<std::uint8_t>(value.available);
  for (const auto& handle : value.handles) out.put_bytes(handle.data(), handle.size());
  out.put_bytes(value.error.data(), value.error.size());
  return out.data;
}

qvac_grid::FlashinferAllreduceIpcHandles decode(const std::vector<std::uint8_t>& bytes) {
  Reader in(bytes);
  qvac_grid::FlashinferAllreduceIpcHandles value;
  value.rank = in.get<std::int64_t>();
  value.world_size = in.get<std::int64_t>();
  value.max_tokens = in.get<std::int64_t>();
  value.hidden_size = in.get<std::int64_t>();
  for (auto& size : value.allocation_sizes) size = in.get<std::uint64_t>();
  value.available = in.get<std::uint8_t>() != 0;
  for (auto& handle : value.handles) {
    handle.resize(in.get<std::uint64_t>());
    in.take(handle.data(), handle.size());
  }
  value.error.resize(in.get<std::uint64_t>());
  in.take(value.error.data(), value.error.size());
  return value;
}

// The worker rendezvous over a plain NCCL control group, which must outlive
// every FlashInfer all-reduce that uses it.
std::shared_ptr<qvac_grid::FlashinferAllreduceRendezvous> make_rendezvous(
    std::shared_ptr<qvac_grid::NcclGroup> control) {
  auto result = std::make_shared<qvac_grid::FlashinferAllreduceRendezvous>();
  result->exchange_handles = [control](const qvac_grid::FlashinferAllreduceIpcHandles& local) {
    std::vector<qvac_grid::FlashinferAllreduceIpcHandles> ranks(
        static_cast<std::size_t>(control->world_size()));
    for (const auto& peer : gather(*control, encode(local))) {
      auto handles = decode(peer);
      if (handles.rank < 0 || handles.rank >= control->world_size())
        throw std::runtime_error("rendezvous received an invalid rank");
      ranks[static_cast<std::size_t>(handles.rank)] = std::move(handles);
    }
    return ranks;
  };
  result->commit_mapping = [control](bool success, std::string_view error) {
    std::vector<std::uint8_t> local{static_cast<std::uint8_t>(success)};
    local.insert(local.end(), error.begin(), error.end());
    for (const auto& peer : gather(*control, local))
      if (peer.empty() || !peer.front())
        throw std::runtime_error(peer.size() > 1 ? std::string(peer.begin() + 1, peer.end())
                                                 : "mapping consensus failed");
  };
  result->barrier = [control](qvac_grid::FlashinferAllreduceIpcPhase) { control->barrier(); };
  return result;
}

int run_rank(const std::filesystem::path& manifest) {
  const int rank = std::stoi(std::getenv("QVAC_GRID_TP_RANK"));
  const int device = rank;
  // The launcher's ID, which the TP group takes as the rank workers' does.
  const std::string tp_id = std::getenv("QVAC_GRID_NCCL_UNIQUE_ID");
  const c10::cuda::CUDAGuard device_guard(device);
  const auto options = at::TensorOptions().device(at::kCUDA, device).dtype(at::kBFloat16);
  qvac_grid::AotKernelPackage package(qvac_grid::KernelManifest::from_file(manifest),
                                      manifest.parent_path());
  const auto module = qvac_grid::compile_flashinfer_module(package, device, "trtllm_comm").path;
  // Small deliberately asymmetric data detects missing ranks and stale graph
  // inputs. Cover more than one message size in the same workspace.
  constexpr int hidden = 256, capacity = 64;
  const auto control = make_group(kControl, device);
  const auto rendezvous = make_rendezvous(control);
  if (::setenv("QVAC_GRID_NCCL_UNIQUE_ID", tp_id.c_str(), 1))
    throw std::runtime_error("setenv failed");
  auto group = std::make_shared<qvac_grid::NcclGroup>(std::vector<int>{device}, module,
                                                      rendezvous, capacity, hidden);
  if (!group->flashinfer_allreduce_enabled())
    throw std::runtime_error("optimized collective not selected");
  for (int rows : {1, 2, 7, 32, capacity}) {
    std::vector<at::Tensor> inputs{at::full({rows, hidden}, rank + 1, options)}, outputs;
    qvac_grid::MultiDeviceCudaGraph graph({device});
    graph.capture([&] {
      outputs = inputs;
      group->all_reduce_sum(outputs);
      return outputs[0];
    }, true);
    for (int iteration = 0; iteration < 5; ++iteration) {
      inputs[0].fill_(iteration + rank + 1);
      graph.replay();
      graph.synchronize();
      if (!at::equal(outputs[0].cpu(), at::full({rows, hidden}, iteration * 2 + 3, at::kBFloat16)))
        throw std::runtime_error("optimized collective replay incorrect");
    }
    if (graph.node_count() == 0) throw std::runtime_error("empty collective graph");
  }
  // Eager graph bridges consume an optimized reduction without first
  // synchronizing the device. Exercise larger messages and immediate
  // allocator reuse, which the small synchronized graph check cannot cover.
  {
    constexpr int width = 2048, max_rows = 4096;
    auto bridges = make_group(kBridges, device, module, rendezvous, max_rows, width);
    if (!bridges->flashinfer_allreduce_enabled())
      throw std::runtime_error("optimized collective not selected for bridges");
    for (int iteration = 0; iteration < 100; ++iteration) {
      const int rows = iteration % 2 ? max_rows : 4;
      const int value = iteration % 16 + 1;
      std::vector<at::Tensor> data{at::full({rows, width}, value + rank, options)};
      bridges->all_reduce_sum(data);
      const at::Tensor copied = data[0].clone();
      // Drop the reduction output before allocating the next consumer's
      // scratch; the bridge must already have an ordered read of it.
      data.clear();
      auto scratch = at::full({rows, width}, -1, copied.options());
      if (!at::equal(copied.cpu(), at::full({rows, width}, 2 * value + 1, at::kBFloat16)))
        throw std::runtime_error("optimized collective eager bridge read stale data");
    }
    bridges->shutdown();
  }
  // Fused all-reduce + residual add + RMSNorm (kARResidualRMSNorm): against
  // an fp32 reference, and a CUDA-graph replay bitwise equal to the eager
  // call. Both ranks draw the same CPU data and take their own summand.
  {
    at::manual_seed(7);
    const double eps = 1e-6;
    for (int rows : {1, 7, capacity}) {
      const auto cpu = at::TensorOptions().dtype(at::kFloat);
      const at::Tensor a0 = at::randn({rows, hidden}, cpu), a1 = at::randn({rows, hidden}, cpu);
      const at::Tensor r = at::randn({rows, hidden}, cpu);
      const at::Tensor w = 1 + 0.1 * at::randn({hidden}, cpu);
      const std::vector<at::Tensor> hidden_in{(rank == 0 ? a0 : a1).to(options)};
      const std::vector<at::Tensor> residual_in{r.to(options)}, gamma{w.to(options)};
      auto eager_hidden = hidden_in, eager_residual = residual_in;
      if (!group->all_reduce_residual_rmsnorm(eager_hidden, eager_residual, gamma, eps))
        throw std::runtime_error("fused all-reduce RMSNorm did not run");
      const at::Tensor sum = a0.to(at::kBFloat16).to(at::kFloat) +
                             a1.to(at::kBFloat16).to(at::kFloat) +
                             r.to(at::kBFloat16).to(at::kFloat);
      const at::Tensor ref = sum * at::rsqrt(sum.pow(2).mean(-1, true) + eps) *
                             w.to(at::kBFloat16).to(at::kFloat);
      const auto close = [](const at::Tensor& got, const at::Tensor& want) {
        return (got.cpu().to(at::kFloat) - want).abs().le(0.02 * want.abs() + 0.02).all().item<bool>();
      };
      if (!close(eager_residual[0], sum) || !close(eager_hidden[0], ref))
        throw std::runtime_error("fused all-reduce RMSNorm differs from the fp32 reference");
      std::vector<at::Tensor> graph_hidden, graph_residual;
      qvac_grid::MultiDeviceCudaGraph graph({device});
      graph.capture([&] {
        graph_hidden = hidden_in;
        graph_residual = residual_in;
        if (!group->all_reduce_residual_rmsnorm(graph_hidden, graph_residual, gamma, eps))
          throw std::runtime_error("fused all-reduce RMSNorm did not run in capture");
        return graph_hidden[0];
      }, true);
      graph.replay();
      graph.synchronize();
      if (!at::equal(graph_hidden[0].cpu(), eager_hidden[0].cpu()) ||
          !at::equal(graph_residual[0].cpu(), eager_residual[0].cpu()))
        throw std::runtime_error("fused all-reduce RMSNorm replay differs from eager");
    }
  }
  // The disable flag wins over a module, and a group built without one never
  // takes it from the environment.
  const auto disabled = make_group(kDisabled, device, module, nullptr, capacity, hidden, true);
  if (disabled->flashinfer_allreduce_enabled()) throw std::runtime_error("disable flag ignored");
  if (::setenv("QVAC_GRID_FLASHINFER_TRTLLM_COMM", module.c_str(), 1))
    throw std::runtime_error("setenv failed");
  const auto unconfigured = make_group(kUnconfigured, device);
  ::unsetenv("QVAC_GRID_FLASHINFER_TRTLLM_COMM");
  if (unconfigured->flashinfer_allreduce_enabled())
    throw std::runtime_error("NcclGroup took a FlashInfer module from the environment");
  const auto calls = group->flashinfer_allreduce_calls();
  group->shutdown();
  if (rank == 0) std::cout << "status=pass optimized_launches=" << calls << '\n';
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  try {
    const std::filesystem::path manifest(argv[1]);
    if (!std::getenv("QVAC_GRID_TP_WORLD_SIZE")) {
      qvac_grid::AotKernelPackage package(qvac_grid::KernelManifest::from_file(manifest),
                                          manifest.parent_path());
      if (!package.manifest().find_flashinfer_module("trtllm_comm")) {
        std::cout << "QVAC_GRID_TEST_SKIPPED: package has no trtllm_comm\n";
        return 0;
      }
      if (torch::cuda::device_count() < 2) {
        std::cout << "QVAC_GRID_TEST_SKIPPED: needs two CUDA devices\n";
        return 0;
      }
      std::string ids;
      for (int group = 0; group < kGroupCount; ++group) ids += hex_unique_id();
      if (::setenv(kGroupIds, ids.c_str(), 1)) throw std::runtime_error("setenv failed");
      return launch_test_ranks(argv);
    }
    return run_rank(manifest);
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
