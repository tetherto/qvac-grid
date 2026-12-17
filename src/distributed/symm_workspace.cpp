#include "qvac_grid/distributed/symm_workspace.h"
#include "qvac_grid/distributed/symmetric_memory.h"
#include "qvac_grid/common/sha256.h"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>
#include <torch/csrc/distributed/c10d/symm_mem/SymmetricMemory.hpp>
#if defined(QVAC_GRID_ENABLE_FLASHINFER_GDN_AOT)
#include "qvac_grid/kernels/tvm_ffi_call.h"
#include <tvm/ffi/container/array.h>
#include <tvm/ffi/reflection/accessor.h>
#endif

#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <tuple>

namespace qvac_grid {
namespace {
void check_cuda(cudaError_t status, const char* operation) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}
void outside_capture(int device) {
  cudaStreamCaptureStatus status;
  check_cuda(cudaStreamIsCapturing(c10::cuda::getCurrentCUDAStream(device), &status),
             "symmetric workspace capture status");
  if (status != cudaStreamCaptureStatusNone)
    throw std::runtime_error("symmetric workspace must be allocated before CUDA graph capture");
}
std::int64_t checked_product(std::int64_t a, std::int64_t b) {
  if (a > std::numeric_limits<std::int64_t>::max() / b)
    throw std::overflow_error("symmetric workspace size overflow");
  return a * b;
}
std::int64_t checked_sum(std::int64_t a, std::int64_t b) {
  if (a > std::numeric_limits<std::int64_t>::max() - b)
    throw std::overflow_error("symmetric workspace size overflow");
  return a + b;
}
}  // namespace

void register_collective_communicator(void* kernel) {
#if defined(QVAC_GRID_ENABLE_FLASHINFER_GDN_AOT)
  static std::mutex mutex;
  static bool registered = false;
  const std::lock_guard lock(mutex);
  if (!kernel) throw std::invalid_argument("missing communicator registration kernel");
  if (registered) return;
  tvm::ffi::Function::InvokeExternC(nullptr, reinterpret_cast<TVMFFISafeCallType>(kernel));
  registered = true;
#else
  throw std::runtime_error("symmetric workspace requires TVM FFI support");
#endif
}

struct SymmetricWorkspace::Impl {
  std::shared_ptr<SymmetricMemoryGroup> group;
  WorkspaceExchange exchange;
  bool multicast = false;
  std::int64_t sm_count = 0;
  std::vector<WorkspaceRequest> requests;
  std::optional<WorkspaceCapacity> capacity;
  bool closed = false;
  SymmetricMemoryGroup::Allocation allocation;
  std::vector<at::Tensor> slabs;
  at::Tensor epoch;
  std::int64_t pull_offset = 0, semaphore_offset = 0, multicast_ptr = 0;
#if defined(QVAC_GRID_ENABLE_FLASHINFER_GDN_AOT)
  std::map<std::tuple<std::int64_t, std::int64_t, std::optional<std::int64_t>>,
           tvm::ffi::ObjectRef> communicators;
#endif
};

SymmetricWorkspace::SymmetricWorkspace(std::shared_ptr<SymmetricMemoryGroup> group,
                                     WorkspaceExchange exchange, bool multicast,
                                     std::int64_t sm_count) : impl_(std::make_unique<Impl>()) {
  impl_->group = std::move(group);
  impl_->exchange = std::move(exchange);
  impl_->multicast = multicast;
  impl_->sm_count = sm_count;
}
SymmetricWorkspace::~SymmetricWorkspace() = default;
bool SymmetricWorkspace::finalized() const noexcept { return impl_->capacity.has_value(); }
bool SymmetricWorkspace::has_multicast() const noexcept { return impl_->multicast; }
void SymmetricWorkspace::request(const WorkspaceRequest& request) {
  if (impl_->closed) throw std::logic_error("symmetric workspace is closed");
  (void)workspace_capacity({request}, impl_->sm_count);
  if (finalized() && !impl_->capacity->fits(request))
    throw std::invalid_argument("request exceeds finalized symmetric workspace capacity");
  impl_->requests.push_back(request);
}
const WorkspaceCapacity& SymmetricWorkspace::capacity() {
  finalize();
  return *impl_->capacity;
}
void SymmetricWorkspace::finalize() {
  auto& ws = *impl_;
  if (ws.closed) throw std::logic_error("symmetric workspace is closed");
  if (finalized()) return;
  const c10::cuda::CUDAGuard guard(ws.group->device());
  outside_capture(ws.group->device());
  const auto cap = workspace_capacity(ws.requests, ws.sm_count);
  std::string identity = std::to_string(cap.push_slot_bytes) + "," +
      std::to_string(cap.pull_bytes) + "," + std::to_string(cap.semaphores);
  for (const auto& request : ws.requests)
    identity += ";" + std::to_string(request.owner.size()) + ":" + request.owner + "," +
        std::to_string(request.push_slot_bytes) + "," + std::to_string(request.pull_bytes) +
        "," + std::to_string(request.semaphores);
  const auto hash = sha256_hex(identity);
  const std::vector<std::uint8_t> digest(hash.begin(), hash.end());
  const auto peers = ws.exchange(digest);
  if (peers.size() != static_cast<std::size_t>(ws.group->world_size()))
    throw std::runtime_error("symmetric workspace request exchange missed a rank");
  for (const auto& peer : peers)
    if (peer != digest)
      throw std::runtime_error("symmetric workspace requests differ across ranks of " + ws.group->name());
  ws.pull_offset = checked_product(cap.push_slot_bytes, 2 * ws.group->world_size());
  ws.semaphore_offset = checked_sum(ws.pull_offset, cap.pull_bytes);
  const auto total = checked_sum(ws.semaphore_offset, checked_product(cap.semaphores, 128));
  ws.allocation = ws.group->empty({total}, at::kByte);
  ws.multicast_ptr = ws.multicast
      ? reinterpret_cast<std::int64_t>(ws.allocation.handle->get_multicast_ptr()) : 0;
  if (ws.multicast && !ws.multicast_ptr)
    throw std::runtime_error("symmetric workspace multicast probe succeeded but allocation has no mapping");
  for (int rank = 0; rank < ws.group->world_size(); ++rank)
    ws.slabs.push_back(ws.allocation.handle->get_buffer(rank, {total}, at::kByte, 0));
  ws.allocation.tensor.zero_();
  ws.epoch = at::zeros({1}, at::TensorOptions().device(at::kCUDA, ws.group->device()).dtype(at::kLong));
  check_cuda(cudaDeviceSynchronize(), "symmetric workspace initialization");
  (void)ws.exchange({0});
  ws.capacity = cap;
}

const tvm::ffi::ObjectRef& SymmetricWorkspace::communicator(
    void* register_kernel, std::int64_t push_blocks, std::int64_t pull_blocks,
    std::optional<std::int64_t> multicast_blocks) {
#if defined(QVAC_GRID_ENABLE_FLASHINFER_GDN_AOT)
  finalize();
  auto& ws = *impl_;
  if (push_blocks <= 0 || pull_blocks <= 0 ||
      (multicast_blocks && (*multicast_blocks <= 0 || !ws.multicast)))
    throw std::invalid_argument("invalid symmetric workspace communicator launch width");
  const auto key = std::make_tuple(push_blocks, pull_blocks, multicast_blocks);
  if (const auto found = ws.communicators.find(key); found != ws.communicators.end())
    return found->second;
  outside_capture(ws.group->device());
  register_collective_communicator(register_kernel);
  const auto& cap = *ws.capacity;
  const auto slice = [&](std::int64_t offset, std::vector<std::int64_t> shape) {
    std::int64_t size = 1;
    for (auto dim : shape) size *= dim;
    tvm::ffi::Array<tvm::ffi::Tensor> views;
    for (const auto& slab : ws.slabs)
      views.push_back(tvm_bridge::owning_tensor(slab.narrow(0, offset, size).view(shape)));
    return views;
  };
  const auto mc_at = [&](std::int64_t offset) { return ws.multicast_ptr ? ws.multicast_ptr + offset : 0; };
  const auto push = tvm::ffi::reflection::GetMethod("sgl.distributed.PushPlane", "__ffi_init__")(
      ws.group->rank(), ws.group->world_size(), slice(0, {2 * ws.group->world_size(), cap.push_slot_bytes}),
      tvm_bridge::owning_tensor(ws.epoch), mc_at(0), push_blocks);
  const auto pull = tvm::ffi::reflection::GetMethod("sgl.distributed.PullPlane", "__ffi_init__")(
      ws.group->rank(), ws.group->world_size(), slice(ws.pull_offset, {cap.pull_bytes}),
      slice(ws.semaphore_offset, {cap.semaphores, 128}), mc_at(ws.pull_offset),
      mc_at(ws.semaphore_offset), pull_blocks);
  auto comm = tvm::ffi::reflection::GetMethod("sgl.distributed.Communicator", "__ffi_init__")(
      push, pull).cast<tvm::ffi::ObjectRef>();
  if (multicast_blocks)
    tvm::ffi::reflection::GetMethod("sgl.distributed.Communicator", "set_pull_multicast_blocks")(
        comm, *multicast_blocks);
  return ws.communicators.emplace(key, std::move(comm)).first->second;
#else
  throw std::runtime_error("symmetric workspace requires TVM FFI support");
#endif
}

void SymmetricWorkspace::close() {
  auto& ws = *impl_;
  if (ws.closed) return;
  if (finalized()) {
    const c10::cuda::CUDAGuard guard(ws.group->device());
    check_cuda(cudaDeviceSynchronize(), "symmetric workspace shutdown");
    (void)ws.exchange({0});
  }
#if defined(QVAC_GRID_ENABLE_FLASHINFER_GDN_AOT)
  ws.communicators.clear();
#endif
  ws.slabs.clear();
  ws.epoch = at::Tensor{};
  ws.allocation = {};
  ws.closed = true;
}

SymmetricWorkspaceRegistry::SymmetricWorkspaceRegistry(
    std::shared_ptr<SymmetricMemoryGroup> group, WorkspaceExchange exchange)
    : group_(std::move(group)), exchange_(std::move(exchange)) {
  if (!group_ || !exchange_) throw std::invalid_argument("symmetric workspace needs its group");
  int sm_count = 0;
  check_cuda(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, group_->device()),
             "symmetric workspace SM count");
  sm_count_ = sm_count;
}
SymmetricWorkspaceRegistry::~SymmetricWorkspaceRegistry() = default;
bool SymmetricWorkspaceRegistry::has_multicast() {
  if (closed_) throw std::logic_error("symmetric workspace group is closed");
  if (multicast_) return *multicast_;
  const c10::cuda::CUDAGuard guard(group_->device());
  outside_capture(group_->device());
  auto probe = group_->empty({1024}, at::kByte);
  const auto peers = exchange_({static_cast<std::uint8_t>(probe.handle->get_multicast_ptr() != nullptr)});
  bool supported = peers.size() == static_cast<std::size_t>(group_->world_size());
  for (const auto& peer : peers) supported &= peer == std::vector<std::uint8_t>{1};
  (void)exchange_({0});
  // Drop local and peer probe mappings on every rank before a caller samples
  // free memory. A peer still owning its mapping can retain the signal pad
  // after this rank's probe has been released.
  probe = {};
  (void)exchange_({0});
  multicast_ = supported;
  return supported;
}
WorkspaceLease SymmetricWorkspaceRegistry::request(WorkspaceRequest request) {
  if (closed_) throw std::logic_error("symmetric workspace group is closed");
  (void)workspace_capacity({request}, sm_count_);
  for (auto it = workspaces_.rbegin(); it != workspaces_.rend(); ++it) {
    if (!(*it)->finalized() || (*it)->capacity().fits(request)) {
      (*it)->request(request);
      return {std::move(request), *it};
    }
  }
  auto workspace = std::make_shared<SymmetricWorkspace>(group_, exchange_, has_multicast(), sm_count_);
  workspace->request(request);
  workspaces_.push_back(workspace);
  return {std::move(request), std::move(workspace)};
}
void SymmetricWorkspaceRegistry::finalize() {
  if (closed_) throw std::logic_error("symmetric workspace group is closed");
  for (const auto& workspace : workspaces_) workspace->finalize();
}
void SymmetricWorkspaceRegistry::close() {
  if (closed_) return;
  for (const auto& workspace : workspaces_) workspace->close();
  workspaces_.clear();
  multicast_.reset();
  closed_ = true;
}
}  // namespace qvac_grid
