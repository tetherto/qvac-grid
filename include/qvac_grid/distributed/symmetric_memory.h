#pragma once

// torch.distributed._symmetric_memory for one process-rank NcclGroup, through
// LibTorch's C++ API (torch/csrc/distributed/c10d/symm_mem). The
// symmetric-memory communicators (TorchSymmMemCommunicator,
// MultimemAllGatherer) allocate with symm_mem.empty and rendezvous on their
// group, whose c10d store carries the rendezvous. Native workers have no torch
// ProcessGroup, so the group registers itself with c10d (set_group_info) over
// a TCPStore that rank 0 hosts on the loopback interface; the port travels
// over the group's NCCL communicator. Symmetric memory is intra-node (CUDA IPC
// and multicast objects), so the loopback store covers every group it can
// serve.

#include <ATen/ATen.h>
#include <c10/util/intrusive_ptr.h>

#include <cstddef>
#include <cstdint>
#include <string>

namespace c10d {
class ProcessGroup;
class Store;
namespace symmetric_memory {
class SymmetricMemory;
}  // namespace symmetric_memory
}  // namespace c10d

namespace qvac_grid {

class NcclGroup;

class SymmetricMemoryGroup final {
 public:
  // One rendezvoused symm_mem.empty() allocation: the local tensor and its
  // handle (buffer, signal-pad and multicast pointers).
  struct Allocation {
    at::Tensor tensor;
    c10::intrusive_ptr<c10d::symmetric_memory::SymmetricMemory> handle;
  };

  // Collective: every rank of `group` constructs it at the same point. The
  // group must be a process-rank group of at least two ranks.
  explicit SymmetricMemoryGroup(NcclGroup& group);
  ~SymmetricMemoryGroup();
  SymmetricMemoryGroup(const SymmetricMemoryGroup&) = delete;
  SymmetricMemoryGroup& operator=(const SymmetricMemoryGroup&) = delete;

  // The c10d group name.
  [[nodiscard]] const std::string& name() const noexcept { return name_; }
  [[nodiscard]] int rank() const noexcept { return rank_; }
  [[nodiscard]] int world_size() const noexcept { return world_size_; }
  [[nodiscard]] int device() const noexcept { return device_; }

  // symm_mem.empty(sizes, dtype, device) followed by
  // symm_mem.rendezvous(tensor, group): collective, outside CUDA-graph capture.
  [[nodiscard]] Allocation empty(at::IntArrayRef sizes, at::ScalarType dtype);

  // symm_mem.get_signal_pad_size / set_signal_pad_size (process-wide).
  [[nodiscard]] static std::size_t signal_pad_size();
  static void set_signal_pad_size(std::size_t bytes);

 private:
  std::string name_;
  int rank_ = 0;
  int world_size_ = 0;
  int device_ = 0;
  c10::intrusive_ptr<c10d::Store> store_;
  // The registry keeps only a weak reference: the group owns it.
  c10::intrusive_ptr<c10d::ProcessGroup> process_group_;
};

}  // namespace qvac_grid
