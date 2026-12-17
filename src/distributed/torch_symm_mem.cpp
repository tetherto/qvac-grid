#include "qvac_grid/distributed/torch_symm_mem.h"

#include "qvac_grid/distributed/symmetric_memory.h"

#include <ATen/core/dispatch/Dispatcher.h>
#include <c10/cuda/CUDAFunctions.h>
#include <cuda_runtime_api.h>
#include <torch/csrc/distributed/c10d/symm_mem/SymmetricMemory.hpp>

#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <utility>
#include <vector>

namespace qvac_grid {
namespace {

constexpr std::int64_t kMiB = 1024 * 1024;

// TorchSymmMemCommunicator._WORLD_SIZES_MULTIMEM.
bool multimem_world_size(int capability_major, int world_size) {
  if (capability_major != 9 && capability_major != 10) return false;
  return world_size == 4 || world_size == 6 || world_size == 8;
}

void call_symm_mem_op(const char* name, const at::Tensor& tensor, const std::string& group) {
  static const auto multimem = c10::Dispatcher::singleton().findSchemaOrThrow(
      "symm_mem::multimem_all_reduce_", "");
  static const auto two_shot = c10::Dispatcher::singleton().findSchemaOrThrow(
      "symm_mem::two_shot_all_reduce_", "");
  const auto& op = std::string_view(name) == "multimem" ? multimem : two_shot;
  std::vector<c10::IValue> stack{tensor, std::string("sum"), group};
  op.callBoxed(&stack);
}

}  // namespace

const std::map<int, std::map<int, std::int64_t>>& torch_symm_mem_all_reduce_max_sizes() {
  static const std::map<int, std::map<int, std::int64_t>> table{
      {9, {{2, 64 * kMiB}, {4, 64 * kMiB}, {6, 128 * kMiB}, {8, 128 * kMiB}}},
      {10, {{2, 64 * kMiB}, {4, 64 * kMiB}, {6, 128 * kMiB}, {8, 128 * kMiB}}},
  };
  return table;
}

TorchSymmMemCommunicator::TorchSymmMemCommunicator(std::shared_ptr<SymmetricMemoryGroup> group,
                                                   int device)
    : group_(std::move(group)), device_(device) {
  if (!group_) throw std::invalid_argument("TorchSymmMemCommunicator needs a group");
  c10::cuda::set_device(static_cast<c10::DeviceIndex>(device_));
  world_size_ = group_->world_size();
  cudaDeviceProp properties{};
  if (cudaGetDeviceProperties(&properties, device_) != cudaSuccess)
    throw std::runtime_error("TorchSymmMemCommunicator: cudaGetDeviceProperties failed");
  device_capability_ = properties.major;
  const auto& table = torch_symm_mem_all_reduce_max_sizes();
  const auto supported = table.find(device_capability_);
  if (supported == table.end()) {
    std::fprintf(stderr,
                 "TorchSymmMemCommunicator: Device capability %d not supported, communicator "
                 "is not available.\n",
                 device_capability_);
    return;
  }
  const auto size = supported->second.find(world_size_);
  if (size == supported->second.end()) {
    std::fprintf(stderr,
                 "TorchSymmMemCommunicator: World size %d not supported, communicator is not "
                 "available.\n",
                 world_size_);
    return;
  }
  max_size_ = size->second;
  // Raise the buffer to the largest prefill payload: 256 MiB for the custom
  // all-reduce and 512 MiB for the fused extend kernels. Both are on by
  // default, so every model gets 512 MiB.
  max_size_ = std::max(max_size_, 256 * kMiB);
  max_size_ = std::max(max_size_, 512 * kMiB);
  auto allocation = group_->empty({max_size_ / static_cast<std::int64_t>(sizeof(at::BFloat16))},
                                  at::kBFloat16);
  if (allocation.handle->get_multicast_ptr() == nullptr) {
    std::fprintf(stderr,
                 "TorchSymmMemCommunicator: torch symmetric memory multicast operations are "
                 "not supported.\n");
    return;
  }
  buffer_ = std::move(allocation.tensor);
  use_multimem_ = multimem_world_size(device_capability_, world_size_);
  disabled_ = false;
}

TorchSymmMemCommunicator::~TorchSymmMemCommunicator() = default;

bool TorchSymmMemCommunicator::should_torch_symm_mem_allreduce(const at::Tensor& input) const {
  if (disabled_) return false;
  if (!input.is_cuda() || input.device().index() != device_) return false;
  if (input.scalar_type() != at::kBFloat16) return false;
  const std::int64_t bytes = input.numel() * static_cast<std::int64_t>(input.element_size());
  if (bytes % 4 != 0) return false;
  return bytes < max_size_;
}

std::optional<at::Tensor> TorchSymmMemCommunicator::all_reduce(const at::Tensor& input,
                                                              std::optional<at::Tensor> out) {
  if (!should_torch_symm_mem_allreduce(input)) return std::nullopt;
  at::Tensor result = out ? *out : at::empty_like(input);
  at::Tensor staged = buffer_.narrow(0, 0, input.numel());
  staged.copy_(input.reshape({-1}));
  call_symm_mem_op(use_multimem_ ? "multimem" : "two_shot", staged, group_->name());
  result.copy_(staged.view(result.sizes()));
  ++calls_;
  return result;
}

}  // namespace qvac_grid
