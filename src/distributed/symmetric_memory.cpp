#include "qvac_grid/distributed/symmetric_memory.h"

#include "qvac_grid/distributed/nccl_group.h"

#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/csrc/distributed/c10d/GroupRegistry.hpp>
#include <torch/csrc/distributed/c10d/ProcessGroup.hpp>
#include <torch/csrc/distributed/c10d/TCPStore.hpp>
#include <torch/csrc/distributed/c10d/symm_mem/SymmetricMemory.hpp>

#include <atomic>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace qvac_grid {
namespace symm = c10d::symmetric_memory;

namespace {

// A c10d backend that only names the group and its rank: every collective
// stays on NcclGroup's NCCL communicator.
class RendezvousOnlyBackend final : public c10d::Backend {
 public:
  RendezvousOnlyBackend(int rank, int size) : c10d::Backend(rank, size) {}
  ~RendezvousOnlyBackend() override = default;
  const std::string getBackendName() const override { return "qvac_grid_symm_mem"; }
};

std::string next_group_name() {
  // Every rank builds its groups in the same order, so the n-th group has
  // the same name on every rank (the store is per group either way).
  static std::atomic<int> counter{0};
  return "qvac_grid_group_" + std::to_string(counter.fetch_add(1));
}

}  // namespace

SymmetricMemoryGroup::SymmetricMemoryGroup(NcclGroup& group) : name_(next_group_name()) {
  if (!group.process_rank_mode() || group.world_size() < 2 || group.devices().size() != 1)
    throw std::invalid_argument(
        "symmetric memory needs a process-rank group of at least two ranks (one CUDA device "
        "per worker process)");
  rank_ = static_cast<int>(group.rank());
  world_size_ = static_cast<int>(group.world_size());
  device_ = group.devices().front();
  c10::cuda::set_device(static_cast<c10::DeviceIndex>(device_));
  c10d::TCPStoreOptions options;
  options.numWorkers = world_size_;
  options.waitWorkers = false;
  std::uint32_t port = 0;
  if (rank_ == 0) {
    options.isServer = true;
    options.port = 0;  // an ephemeral port
    store_ = c10::make_intrusive<c10d::TCPStore>("127.0.0.1", options);
    port = static_cast<std::uint32_t>(
        static_cast<c10d::TCPStore*>(store_.get())->getPort());
  }
  std::vector<std::uint8_t> bytes(sizeof(port));
  std::memcpy(bytes.data(), &port, sizeof(port));
  const auto gathered = group.all_gather_bytes(bytes);
  std::memcpy(&port, gathered.front().data(), sizeof(port));
  if (port == 0 || port > 65535)
    throw std::runtime_error("symmetric-memory store: invalid port from rank 0");
  if (rank_ != 0) {
    options.isServer = false;
    options.port = static_cast<std::uint16_t>(port);
    store_ = c10::make_intrusive<c10d::TCPStore>("127.0.0.1", options);
  }
  symm::set_group_info(name_, rank_, world_size_, store_);
  // CUDASymmetricMemoryAllocator::rendezvous resolves the c10d process group
  // registered under the name (its rank, size and store), as Python's
  // group.group_name does; a backend-less ProcessGroup over the store is
  // all it reads.
  process_group_ = c10::make_intrusive<c10d::ProcessGroup>(store_, rank_, world_size_);
  // The group's name and rank live on its default backend; this one runs
  // no collectives (symmetric memory exchanges through the store).
  auto backend = c10::make_intrusive<RendezvousOnlyBackend>(rank_, world_size_);
  for (const auto type : {c10::DeviceType::CPU, c10::DeviceType::CUDA})
    process_group_->setBackend(type, c10d::ProcessGroup::BackendType::CUSTOM, backend);
  process_group_->setDefaultBackend(c10d::ProcessGroup::BackendType::CUSTOM);
  process_group_->setGroupName(name_);
  c10d::register_process_group(name_, process_group_);
}

SymmetricMemoryGroup::~SymmetricMemoryGroup() = default;

SymmetricMemoryGroup::Allocation SymmetricMemoryGroup::empty(at::IntArrayRef sizes,
                                                             at::ScalarType dtype) {
  c10::cuda::set_device(static_cast<c10::DeviceIndex>(device_));
  std::vector<std::int64_t> strides(sizes.size(), 1);
  for (std::size_t dim = sizes.size(); dim-- > 1;)
    strides[dim - 1] = strides[dim] * sizes[dim];
  Allocation allocation;
  allocation.tensor = symm::empty_strided_p2p(sizes, strides, dtype,
                                              c10::Device(c10::kCUDA, device_), name_,
                                              std::nullopt);
  allocation.handle = symm::rendezvous(allocation.tensor, name_);
  return allocation;
}

std::size_t SymmetricMemoryGroup::signal_pad_size() { return symm::get_signal_pad_size(); }

void SymmetricMemoryGroup::set_signal_pad_size(std::size_t bytes) {
  symm::set_signal_pad_size(bytes);
}

}  // namespace qvac_grid
