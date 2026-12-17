#pragma once

#include <ATen/ATen.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace qvac_grid {

struct FlashinferAllreduceIpcHandles {
  std::int64_t rank = -1;
  std::int64_t world_size = 0;
  std::int64_t max_tokens = 0;
  std::int64_t hidden_size = 0;
  std::array<std::uint64_t, 3> allocation_sizes{};
  std::array<std::vector<std::byte>, 3> handles;
  bool available = false;
  std::string error;
};

enum class FlashinferAllreduceIpcPhase {
  Quiesced,
  Closed,
};

// Worker-owned rendezvous. Implementations must use bounded host IPC and must
// remain alive until shutdown() returns.
struct FlashinferAllreduceRendezvous {
  std::function<std::vector<FlashinferAllreduceIpcHandles>(
      const FlashinferAllreduceIpcHandles&)>
      exchange_handles;
  // FlashInfer's TRT-LLM workspace uses CUDA VMM allocations shared
  // as POSIX file descriptors.  SCM_RIGHTS ownership transfers are provided by
  // the process launcher; the all-reduce owner imports and closes the returned
  // descriptors.
  std::function<std::vector<std::array<int, 3>>(
      const std::array<int, 3>&)>
      exchange_fds;
  std::function<void(bool, std::string_view)> commit_mapping;
  std::function<void(FlashinferAllreduceIpcPhase)> barrier;
};

// Direct C++ owner for FlashInfer's TRT-LLM all-reduce fusion module, resolved
// through the runtime compile sidecar before construction. This owner only
// invokes the module's TVM-FFI exports; it executes no Python or compiler.
class FlashinferAllreduce final {
 public:
  FlashinferAllreduce(
      std::string module_path,
      std::vector<int> devices,
      std::int64_t max_tokens,
      std::int64_t hidden_size,
      std::int64_t global_rank = 0,
      std::int64_t world_size = 0,
      std::shared_ptr<FlashinferAllreduceRendezvous> rendezvous = nullptr);
  ~FlashinferAllreduce();

  FlashinferAllreduce(const FlashinferAllreduce&) = delete;
  FlashinferAllreduce& operator=(const FlashinferAllreduce&) = delete;

  [[nodiscard]] bool can_run(
      const std::vector<at::Tensor>& inputs) const;
  [[nodiscard]] std::vector<at::Tensor> all_reduce(
      const std::vector<at::Tensor>& inputs);
  // AllReduceFusionPattern.kARResidualRMSNorm through FlashInfer's
  // trtllm_allreduce_fusion kernel: per device, residual_out = sum(inputs)
  // + residual and norm_out = RMSNorm(residual_out) * gamma, in one kernel
  // (fp32 accumulation, PDL launch, FlashInfer's one-shot heuristic). gamma
  // is the norm's effective [H] weight (Gemma passes 1 + weight). Returns
  // {norm_out, residual_out}, one fresh tensor per device.
  [[nodiscard]] std::pair<std::vector<at::Tensor>, std::vector<at::Tensor>>
  all_reduce_residual_rmsnorm(const std::vector<at::Tensor>& inputs,
                              const std::vector<at::Tensor>& residuals,
                              const std::vector<at::Tensor>& gammas, double eps);
  // The plain all_reduce picks one-shot up to `limit` MiB of FlashInfer's
  // communication size instead of FlashInfer's own threshold (a package's
  // per-GPU flashinfer_allreduce entry). The fused pattern keeps FlashInfer's.
  void set_oneshot_max_comm_mib(double limit);
  [[nodiscard]] std::uint64_t call_count() const;
  void shutdown();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// FlashInfer's MNNVL all-reduce + residual + RMSNorm fusion, the automatic
// choice on SM10x. One process per rank: the workspace is a CUDA VMM
// allocation per rank, shared as POSIX file descriptors over AF_UNIX
// SCM_RIGHTS and bound to an NVLink multicast object created by rank 0. Only
// the kARResidualRMSNorm pattern is exposed.
class FlashinferMnnvlAllreduce final {
 public:
  FlashinferMnnvlAllreduce(std::string module_path, int device, std::int64_t rank,
                           std::int64_t world_size, std::int64_t max_tokens,
                           std::int64_t hidden_size,
                           std::shared_ptr<FlashinferAllreduceRendezvous> rendezvous);
  ~FlashinferMnnvlAllreduce();

  FlashinferMnnvlAllreduce(const FlashinferMnnvlAllreduce&) = delete;
  FlashinferMnnvlAllreduce& operator=(const FlashinferMnnvlAllreduce&) = delete;

  // cuDeviceGetAttribute(CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED), as
  // flashinfer.comm.mnnvl.is_multicast_supported.
  [[nodiscard]] static bool multicast_supported(int device);
  [[nodiscard]] bool can_run(const at::Tensor& input) const;
  // residual_out = sum over ranks(input) + residual, norm_out =
  // RMSNorm(residual_out) * gamma; MNNVLAllreduceFusionStrategy.AUTO picks
  // one- or two-shot. Returns {norm_out, residual_out}.
  [[nodiscard]] std::pair<at::Tensor, at::Tensor> residual_rmsnorm(
      const at::Tensor& input, const at::Tensor& residual, const at::Tensor& gamma,
      double eps);
  [[nodiscard]] std::uint64_t call_count() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace qvac_grid
