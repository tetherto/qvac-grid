#pragma once

// TorchSymmMemCommunicator: a bf16 all-reduce through one symmetric buffer and
// torch's symm_mem::multimem_all_reduce_ or symm_mem::two_shot_all_reduce_
// (LibTorch CUDA kernels, called through the dispatcher). Enabled by
// --enable-torch-symm-mem; the group tries it after the custom all-reduce and
// before NCCL.

#include <ATen/ATen.h>

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>

namespace qvac_grid {

class SymmetricMemoryGroup;

// all_reduce_utils.TORCH_SYMM_MEM_ALL_REDUCE_MAX_SIZES: compute capability
// major -> world size -> buffer bytes.
[[nodiscard]] const std::map<int, std::map<int, std::int64_t>>&
torch_symm_mem_all_reduce_max_sizes();

class TorchSymmMemCommunicator final {
 public:
  // Rendezvous on `group` (collective). Disabled, with a warning,
  // when the compute capability or world size has no table entry or the
  // buffer has no multicast address.
  TorchSymmMemCommunicator(std::shared_ptr<SymmetricMemoryGroup> group, int device);
  ~TorchSymmMemCommunicator();
  TorchSymmMemCommunicator(const TorchSymmMemCommunicator&) = delete;
  TorchSymmMemCommunicator& operator=(const TorchSymmMemCommunicator&) = delete;

  [[nodiscard]] bool disabled() const noexcept { return disabled_; }
  [[nodiscard]] std::int64_t max_size() const noexcept { return max_size_; }
  // multimem (world sizes 4, 6, 8 on SM 9.x/10.x) or two-shot.
  [[nodiscard]] bool uses_multimem() const noexcept { return use_multimem_; }
  // should_torch_symm_mem_allreduce: enabled, on this device, bf16, a byte
  // size that is a multiple of 4 and below max_size.
  [[nodiscard]] bool should_torch_symm_mem_allreduce(const at::Tensor& input) const;
  // all_reduce(inp, out=None): stage into the buffer, reduce, copy out.
  // Returns nullopt when should_torch_symm_mem_allreduce declines.
  std::optional<at::Tensor> all_reduce(const at::Tensor& input,
                                       std::optional<at::Tensor> out = std::nullopt);
  [[nodiscard]] std::uint64_t call_count() const noexcept { return calls_; }

 private:
  std::shared_ptr<SymmetricMemoryGroup> group_;
  at::Tensor buffer_;
  int device_ = 0;
  int device_capability_ = 0;
  int world_size_ = 0;
  std::int64_t max_size_ = 0;
  bool disabled_ = true;
  bool use_multimem_ = false;
  std::uint64_t calls_ = 0;
};

}  // namespace qvac_grid
