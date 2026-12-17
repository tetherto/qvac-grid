#include "qvac_grid/distributed/custom_all_reduce_v2.h"

#include "qvac_grid/distributed/collective_topology.h"
#include "qvac_grid/distributed/symmetric_memory.h"
#include "qvac_grid/distributed/symm_workspace.h"

#include <ATen/DLConvertor.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <torch/csrc/distributed/c10d/symm_mem/SymmetricMemory.hpp>
#if defined(QVAC_GRID_ENABLE_FLASHINFER_GDN_AOT)
#include "qvac_grid/kernels/tvm_ffi_call.h"

#include <tvm/ffi/container/array.h>
#include <tvm/ffi/reflection/accessor.h>
#endif

#include <cstring>
#include <algorithm>
#include <map>
#include <optional>
#include <exception>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>

namespace qvac_grid {
namespace {

constexpr std::int64_t kSemaphoreBytes = 128;

void check_cuda(cudaError_t status, const char* operation) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

#if defined(QVAC_GRID_ENABLE_FLASHINFER_GDN_AOT)
using CommunicatorRef = tvm::ffi::ObjectRef;

// Non-owning tensor allocator: the data already exists. Lets a peer's buffer
// appear on the local device; peer access makes the address valid there.
struct ExistingData {
  void* data;
  void AllocData(DLTensor* tensor) { tensor->data = data; }
  void FreeData(DLTensor*) {}
};

tvm::ffi::Tensor bytes_view(void* data, std::vector<std::int64_t> shape, int device) {
  return tvm::ffi::Tensor::FromNDAlloc(ExistingData{data},
                                       tvm::ffi::ShapeView(shape.data(), shape.size()),
                                       DLDataType{kDLUInt, 8, 1}, DLDevice{kDLCUDA, device});
}
#else
struct CommunicatorRef {};
#endif

// custom_all_reduce_utils.is_weak_contiguous.
bool is_weak_contiguous(const at::Tensor& input) {
  return input.is_contiguous() ||
         static_cast<std::int64_t>(input.storage().nbytes()) -
                 input.storage_offset() * static_cast<std::int64_t>(input.element_size()) ==
             input.numel() * static_cast<std::int64_t>(input.element_size());
}

bool stream_capturing(int device) {
  cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
  check_cuda(cudaStreamIsCapturing(c10::cuda::getCurrentCUDAStream(device).stream(), &status),
             "cudaStreamIsCapturing");
  return status == cudaStreamCaptureStatusActive;
}

// The cudaIpc handle of the allocation holding `pointer` and the pointer's
// offset in it.
struct IpcHandle {
  cudaIpcMemHandle_t handle{};
  std::uint64_t offset = 0;
};

IpcHandle ipc_handle_of(const void* pointer) {
  CUdeviceptr base = 0;
  std::size_t size = 0;
  const CUresult status =
      cuMemGetAddressRange(&base, &size, reinterpret_cast<CUdeviceptr>(pointer));
  if (status != CUDA_SUCCESS) {
    const char* name = nullptr;
    cuGetErrorName(status, &name);
    throw std::runtime_error(std::string("cuMemGetAddressRange failed: ") +
                             (name ? name : "unknown"));
  }
  IpcHandle result;
  check_cuda(cudaIpcGetMemHandle(&result.handle, reinterpret_cast<void*>(base)),
             "cudaIpcGetMemHandle");
  result.offset = reinterpret_cast<std::uintptr_t>(pointer) - static_cast<std::uintptr_t>(base);
  return result;
}

constexpr std::size_t kIpcRecordBytes = sizeof(cudaIpcMemHandle_t) + sizeof(std::uint64_t);

void append_ipc_record(std::vector<std::uint8_t>& bytes, const IpcHandle& record) {
  const auto* handle = reinterpret_cast<const std::uint8_t*>(&record.handle);
  bytes.insert(bytes.end(), handle, handle + sizeof(cudaIpcMemHandle_t));
  const auto* offset = reinterpret_cast<const std::uint8_t*>(&record.offset);
  bytes.insert(bytes.end(), offset, offset + sizeof(std::uint64_t));
}

IpcHandle read_ipc_record(const std::vector<std::uint8_t>& bytes, std::size_t index) {
  if ((index + 1) * kIpcRecordBytes > bytes.size())
    throw std::runtime_error("CustomAllReduceV2: truncated IPC handle exchange");
  IpcHandle record;
  std::memcpy(&record.handle, bytes.data() + index * kIpcRecordBytes, sizeof(cudaIpcMemHandle_t));
  std::memcpy(&record.offset, bytes.data() + index * kIpcRecordBytes + sizeof(cudaIpcMemHandle_t),
              sizeof(std::uint64_t));
  return record;
}

}  // namespace

struct CustomAllReduceV2::Impl {
  // The devices of the ranks this process runs: every rank's, or this
  // process-rank worker's one.
  std::vector<int> devices;
  std::int64_t world_size = 0;
  std::optional<CustomAllReduceV2ProcessRank> process;
  CustomAllReduceV2Layout layout;
  CustomAllReduceV2Kernels kernels;
  std::optional<WorkspaceLease> lease;
  // Per rank this process runs: the symmetric slab, the rank-local push
  // counter and the device-side CUDA-graph pointer table (one row of
  // world_size pointers per graph-captured input).
  std::vector<at::Tensor> slabs;
  std::vector<at::Tensor> push_counters;
  std::vector<at::Tensor> graph_params;
  // Every rank's slab as this process addresses it (its own, a peer's through
  // peer access, or a peer's cudaIpc mapping).
  std::vector<void*> slab_pointers;
  // The open-handle cache: peer allocations mapped here, closed with the
  // communicator.
  std::map<std::string, void*> opened;
  // The process-rank workspace in the group's symmetric memory, and its
  // multicast address (null without one).
  std::optional<SymmetricMemoryGroup::Allocation> symmetric;
  void* multicast = nullptr;
  // Declared after the tensors so they are destroyed first: the pointer holder
  // goes before the workspace.
  std::vector<CommunicatorRef> communicators;
  // Captured inputs awaiting registration: this process's pointer of each
  // rank it runs, per row.
  std::vector<std::vector<std::int64_t>> graph_inputs;
  std::int64_t graph_counter = 0;
  bool graph_mode_allowed = false;
  bool closed = false;
  std::uint64_t calls = 0;

  [[nodiscard]] std::int64_t local_ranks() const noexcept {
    return static_cast<std::int64_t>(devices.size());
  }

  [[nodiscard]] bool can_use_graph() const {
    return graph_mode_allowed && stream_capturing(devices.front());
  }

  // Opens one handle: the peer allocation's base here plus the offset.
  void* open_ipc(const IpcHandle& record) {
    const std::string key(reinterpret_cast<const char*>(&record.handle),
                          sizeof(cudaIpcMemHandle_t));
    auto found = opened.find(key);
    if (found == opened.end()) {
      void* base = nullptr;
      check_cuda(cudaIpcOpenMemHandle(&base, record.handle, cudaIpcMemLazyEnablePeerAccess),
                 "cudaIpcOpenMemHandle");
      found = opened.emplace(key, base).first;
    }
    return static_cast<std::uint8_t*>(found->second) + record.offset;
  }

  // Every rank's address of one local pointer per row: this rank's own and, for
  // each peer, the mapping of the handle it sent (exchanged over the group).
  std::vector<std::vector<void*>> exchange_pointers(const std::vector<const void*>& local) {
    const auto& group = *process;
    std::vector<std::uint8_t> payload;
    payload.reserve(local.size() * kIpcRecordBytes);
    for (const void* pointer : local) append_ipc_record(payload, ipc_handle_of(pointer));
    const auto gathered = group.all_gather(payload);
    if (static_cast<std::int64_t>(gathered.size()) != world_size)
      throw std::runtime_error("CustomAllReduceV2: the exchange missed a rank");
    std::vector<std::vector<void*>> rows(local.size(), std::vector<void*>(world_size));
    for (std::int64_t rank = 0; rank < world_size; ++rank) {
      if (gathered[rank].size() != payload.size())
        throw std::runtime_error("CustomAllReduceV2: ranks exchanged different input counts");
      for (std::size_t row = 0; row < local.size(); ++row)
        rows[row][rank] = rank == group.rank ? const_cast<void*>(local[row])
                                             : open_ipc(read_ipc_record(gathered[rank], row));
    }
    return rows;
  }

  void register_graph_inputs() {
    if (graph_inputs.empty()) return;
    for (int device : devices)
      if (stream_capturing(device))
        throw std::runtime_error("Cannot register graph inputs while capturing CUDA graph");
    const auto count = static_cast<std::int64_t>(graph_inputs.size());
    at::Tensor rows = at::empty({count, world_size}, at::TensorOptions().dtype(at::kLong));
    auto* values = rows.data_ptr<std::int64_t>();
    if (process) {
      std::vector<const void*> local;
      local.reserve(graph_inputs.size());
      for (const auto& row : graph_inputs) local.push_back(reinterpret_cast<const void*>(row.front()));
      const auto pointers = exchange_pointers(local);
      for (std::int64_t row = 0; row < count; ++row)
        for (std::int64_t rank = 0; rank < world_size; ++rank)
          values[row * world_size + rank] = reinterpret_cast<std::int64_t>(pointers[row][rank]);
    } else {
      for (std::int64_t row = 0; row < count; ++row)
        for (std::int64_t rank = 0; rank < world_size; ++rank)
          values[row * world_size + rank] = graph_inputs[row][rank];
    }
    for (std::int64_t local = 0; local < local_ranks(); ++local) {
      const c10::cuda::CUDAGuard guard(devices[local]);
      graph_params[local].narrow(0, graph_counter, count).copy_(rows);
    }
    // The rows must be visible before any (PDL-chained) graph replay.
    for (int device : devices) {
      const c10::cuda::CUDAGuard guard(device);
      check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize(graph inputs)");
    }
    graph_counter += count;
    graph_inputs.clear();
  }

  // Workspace initialization after the slabs exist and every rank's address is
  // known: one PushPlane/PullPlane/Communicator per rank this process runs.
  void init_communicators() {
#if defined(QVAC_GRID_ENABLE_FLASHINFER_GDN_AOT)
    if (!communicators.empty()) return;
    const auto& cfg = layout.config;
    if (lease) {
      communicators.push_back(lease->workspace->communicator(kernels.register_communicator,
          cfg.num_push_blocks, cfg.num_pull_blocks, cfg.num_mc_blocks));
      return;
    }
    register_collective_communicator(kernels.register_communicator);
    const auto push_init =
        tvm::ffi::reflection::GetMethod("sgl.distributed.PushPlane", "__ffi_init__");
    const auto pull_init =
        tvm::ffi::reflection::GetMethod("sgl.distributed.PullPlane", "__ffi_init__");
    const auto communicator_init =
        tvm::ffi::reflection::GetMethod("sgl.distributed.Communicator", "__ffi_init__");
    const std::int64_t push_slots = 2 * world_size;
    // mc_at: the multicast address of a workspace offset, 0 without one.
    const auto mc_at = [&](std::int64_t offset) {
      return multicast == nullptr
                 ? std::int64_t{0}
                 : static_cast<std::int64_t>(reinterpret_cast<std::uintptr_t>(multicast)) + offset;
    };
    for (std::int64_t local = 0; local < local_ranks(); ++local) {
      const int device = devices[local];
      const std::int64_t rank = process ? process->rank : local;
      // slice_all: the same sub-range of every rank's slab, as addressed here.
      const auto slice_all = [&](std::int64_t offset, std::vector<std::int64_t> shape) {
        tvm::ffi::Array<tvm::ffi::Tensor> views;
        for (void* slab : slab_pointers)
          views.push_back(bytes_view(static_cast<std::uint8_t*>(slab) + offset, shape, device));
        return views;
      };
      const tvm::ffi::Any push =
          push_init(rank, world_size, slice_all(0, {push_slots, layout.max_push_size}),
                    tvm_bridge::owning_tensor(push_counters[local]), mc_at(0), cfg.num_push_blocks);
      const tvm::ffi::Any pull =
          pull_init(rank, world_size, slice_all(layout.pull_offset, {layout.max_pull_size}),
                    slice_all(layout.semaphore_offset,
                        {std::max(cfg.workspace_sm_count, cfg.num_pull_blocks), kSemaphoreBytes}),
                    mc_at(layout.pull_offset), mc_at(layout.semaphore_offset), cfg.num_pull_blocks);
      communicators.push_back(communicator_init(push, pull).cast<tvm::ffi::ObjectRef>());
      if (cfg.num_mc_blocks)
        tvm::ffi::reflection::GetMethod("sgl.distributed.Communicator",
                                        "set_pull_multicast_blocks")(communicators.back(),
                                                                     *cfg.num_mc_blocks);
    }
    // Rank 0 logs it.
    if (!process || process->rank == 0)
      std::cerr << "CustomAllReduceV2 All Reduce config: symmetric_memory = "
                << static_cast<double>(layout.total_bytes) / (1024.0 * 1024.0)
                << " MB, local_buffer = "
                << static_cast<double>(graph_params.front().nbytes() +
                                       push_counters.front().nbytes()) /
                       (1024.0 * 1024.0)
                << " MB, multicast = " << (cfg.num_mc_blocks ? "True" : "False") << ", pull = "
                << (layout.max_pull_size > 0 ? "True" : "False") << '\n';
#endif
  }

  // The workspace allocation for a process-rank worker: one symmetric
  // allocation (every rank's slab and the multicast address come from the
  // rendezvous), this rank's slab zeroed before any rank uses it. Without a
  // multicast address, or without the pull half, no multicast blocks.
  void allocate_symmetric_workspace() {
    const int device = devices.front();
    const c10::cuda::CUDAGuard guard(device);
    auto allocation = process->symmetric_memory->empty({layout.total_bytes}, at::kByte);
    if (allocation.handle->get_rank() != process->rank)
      throw std::runtime_error("CustomAllReduceV2: symmetric memory group does not match the "
                               "TP group");
    // symm_mem.get_buffer(rank, [total_bytes], uint8) for every rank.
    for (std::int64_t rank = 0; rank < world_size; ++rank)
      slab_pointers.push_back(allocation.handle
                                  ->get_buffer(static_cast<int>(rank), {layout.total_bytes},
                                               at::kByte, 0)
                                  .data_ptr());
    multicast = allocation.handle->get_multicast_ptr();
    allocation.tensor.zero_();
    const auto options = at::TensorOptions().device(at::kCUDA, device);
    push_counters.push_back(at::zeros({1}, options.dtype(at::kLong)));
    graph_params.push_back(
        at::zeros({kCustomAllReduceV2MaxGraphInputs, world_size}, options.dtype(at::kLong)));
    check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize(CustomAllReduceV2 workspace)");
    // dist.barrier(group).
    (void)process->all_gather({0});
    slabs.push_back(allocation.tensor);
    symmetric = std::move(allocation);
    if (multicast == nullptr || layout.max_pull_size == 0) layout.config.num_mc_blocks.reset();
  }

  // The rank workspaces (zeroed: the push slots' lamport markers and the
  // semaphores must start at zero; the pull buffer rides along).
  void allocate_workspace() {
    const auto& cfg = layout.config;
    for (int device : devices) {
      const c10::cuda::CUDAGuard guard(device);
      const auto options = at::TensorOptions().device(at::kCUDA, device);
      slabs.push_back(at::zeros({layout.total_bytes}, options.dtype(at::kByte)));
      push_counters.push_back(at::zeros({1}, options.dtype(at::kLong)));
      graph_params.push_back(
          at::zeros({kCustomAllReduceV2MaxGraphInputs, world_size}, options.dtype(at::kLong)));
    }
    for (int device : devices) {
      const c10::cuda::CUDAGuard guard(device);
      check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize(CustomAllReduceV2 workspace)");
    }
  }
};

namespace {

void validate_kernels(const CustomAllReduceV2Kernels& kernels) {
  if (kernels.register_communicator == nullptr || kernels.all_reduce == nullptr)
    throw std::invalid_argument("CustomAllReduceV2 kernels are missing");
}

}  // namespace

CustomAllReduceV2::CustomAllReduceV2(std::vector<int> devices,
                                     const CustomAllReduceV2Config& config,
                                     CustomAllReduceV2Kernels kernels)
    : impl_(std::make_unique<Impl>()) {
  if (devices.size() < 2) throw std::invalid_argument("CustomAllReduceV2 needs two or more ranks");
  validate_kernels(kernels);
  auto& impl = *impl_;
  impl.devices = std::move(devices);
  impl.world_size = static_cast<std::int64_t>(impl.devices.size());
  impl.kernels = kernels;
  impl.layout = custom_all_reduce_v2_layout(config, impl.world_size);
  if (impl.layout.config.num_mc_blocks && cuda_multicast_available(impl.devices))
    throw std::runtime_error(
        "CustomAllReduceV2 uses multicast (NVLS) at world size " +
        std::to_string(impl.world_size) +
        " on these devices, which the native runtime does not implement");
  // has_multicast is false: no multicast blocks.
  impl.layout.config.num_mc_blocks.reset();
#if !defined(QVAC_GRID_ENABLE_FLASHINFER_GDN_AOT)
  throw std::runtime_error("CustomAllReduceV2 requires the TVM-FFI-enabled native build");
#else
  enable_cuda_peer_access(impl.devices);
  impl.allocate_workspace();
  for (const auto& slab : impl.slabs) impl.slab_pointers.push_back(slab.data_ptr());
  impl.init_communicators();
#endif
}

CustomAllReduceV2::CustomAllReduceV2(CustomAllReduceV2ProcessRank process,
                                     const CustomAllReduceV2Config& config,
                                     CustomAllReduceV2Kernels kernels)
    : impl_(std::make_unique<Impl>()) {
  if (process.world_size < 2 || process.rank < 0 || process.rank >= process.world_size ||
      process.device < 0 || !process.all_gather)
    throw std::invalid_argument("invalid process-rank CustomAllReduceV2 topology");
  validate_kernels(kernels);
  auto& impl = *impl_;
  impl.devices = {process.device};
  impl.world_size = process.world_size;
  impl.process = std::move(process);
  impl.kernels = kernels;
  impl.layout = custom_all_reduce_v2_layout(config, impl.world_size);
  if (!impl.process->symmetric_memory) {
    // The config uses multicast where every rank's device supports it;
    // cudaIpc-mapped workspaces have no multicast address, so a configuration
    // that would use one is refused (each rank decides the same way).
    if (impl.layout.config.num_mc_blocks && cuda_multicast_available(impl.devices))
      throw std::runtime_error(
          "CustomAllReduceV2 uses multicast (NVLS) at world size " +
          std::to_string(impl.world_size) +
          " on these devices, which needs the group's symmetric memory");
    impl.layout.config.num_mc_blocks.reset();
  }
#if !defined(QVAC_GRID_ENABLE_FLASHINFER_GDN_AOT)
  throw std::runtime_error("CustomAllReduceV2 requires the TVM-FFI-enabled native build");
#else
  const c10::cuda::CUDAGuard guard(impl.devices.front());
  if (impl.process->workspaces) {
    impl.lease = impl.process->workspaces->request({"custom_all_reduce_v2",
        impl.layout.max_push_size, impl.layout.max_pull_size,
        impl.layout.max_pull_size > 0 ? config.num_pull_blocks : 0});
    if (!impl.lease->workspace->has_multicast() || impl.layout.max_pull_size == 0)
      impl.layout.config.num_mc_blocks.reset();
    impl.graph_params.push_back(at::zeros({kCustomAllReduceV2MaxGraphInputs, impl.world_size},
        at::TensorOptions().device(at::kCUDA, impl.devices.front()).dtype(at::kLong)));
    // Requests from other consumers can still grow this group's workspace.
    return;
  } else if (impl.process->symmetric_memory) {
    impl.allocate_symmetric_workspace();
  } else {
    impl.allocate_workspace();
    // Every rank's slab, mapped through the handle it sent.
    impl.slab_pointers = impl.exchange_pointers({impl.slabs.front().data_ptr()}).front();
  }
  impl.init_communicators();
#endif
}

void CustomAllReduceV2::close() {
  if (!impl_ || impl_->closed) return;
  impl_->closed = true;
  if (!impl_->process) return;
  for (int device : impl_->devices) {
    const c10::cuda::CUDAGuard guard(device);
    check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize(CustomAllReduceV2 close)");
  }
  // dist.barrier: no rank drops its workspace while a peer may still read it.
  (void)impl_->process->all_gather({0});
}

CustomAllReduceV2::~CustomAllReduceV2() {
  if (!impl_) return;
  for (int device : impl_->devices) {
    cudaSetDevice(device);
    cudaDeviceSynchronize();
  }
  impl_->communicators.clear();
  for (const auto& [handle, base] : impl_->opened) {
    (void)handle;
    cudaIpcCloseMemHandle(base);
  }
}

bool CustomAllReduceV2::should_custom_ar(const std::vector<at::Tensor>& inputs) const {
  const auto& impl = *impl_;
  if (static_cast<std::int64_t>(inputs.size()) != impl.local_ranks()) return false;
  const at::Tensor& input = inputs.front();
  // Supported dtypes; other dtypes (token ids, for example) reduce with NCCL.
  const auto dtype = input.scalar_type();
  if (dtype != at::kBFloat16 && dtype != at::kHalf && dtype != at::kFloat) return false;
  const std::int64_t nbytes = input.numel() * static_cast<std::int64_t>(input.element_size());
  // Custom all-reduce requires input byte sizes that are multiples of 16.
  if (nbytes % 16 != 0) return false;
  for (const auto& rank_input : inputs)
    if (!is_weak_contiguous(rank_input)) return false;
  if (!custom_all_reduce_v2_pick(impl.layout.config, nbytes, impl.can_use_graph())) return false;
  // The package ships only the bfloat16 instantiations the runtime's reductions
  // use.
  if (dtype != at::kBFloat16)
    throw std::runtime_error("CustomAllReduceV2 has no packaged kernel for dtype " +
                             std::string(c10::toString(input.scalar_type())));
  return true;
}

std::vector<at::Tensor> CustomAllReduceV2::all_reduce(const std::vector<at::Tensor>& inputs) {
  auto& impl = *impl_;
  if (impl.closed) throw std::logic_error("custom all-reduce is closed");
  impl.init_communicators();
  const at::Tensor& first = inputs.front();
  const std::int64_t nbytes = first.numel() * static_cast<std::int64_t>(first.element_size());
  const auto choice = custom_all_reduce_v2_pick(impl.layout.config, nbytes, impl.can_use_graph());
  if (!choice) throw std::runtime_error("CustomAllReduceV2: no config for " + std::to_string(nbytes) + " bytes");
  std::int64_t row = -1;
  if (choice->use_graph) {
    row = impl.graph_counter + static_cast<std::int64_t>(impl.graph_inputs.size());
    if (row >= kCustomAllReduceV2MaxGraphInputs)
      throw std::runtime_error("CustomAllReduceV2: graph input table overflow");
    std::vector<std::int64_t> pointers;
    for (const auto& input : inputs)
      pointers.push_back(reinterpret_cast<std::int64_t>(input.data_ptr()));
    impl.graph_inputs.push_back(std::move(pointers));
  }
  std::vector<at::Tensor> outputs;
#if defined(QVAC_GRID_ENABLE_FLASHINFER_GDN_AOT)
  const std::string algo(custom_all_reduce_v2_algo_name(choice->algo));
  const auto kernel = reinterpret_cast<TVMFFISafeCallType>(impl.kernels.all_reduce);
  outputs.reserve(inputs.size());
  for (std::int64_t local = 0; local < impl.local_ranks(); ++local) {
    const at::Device device(at::kCUDA, impl.devices[local]);
    tvm::ffi::Any result;
    if (row >= 0)
      result = tvm_ffi_call(kernel, device, impl.communicators[local],
                            OwnedTensor{inputs[local]}, algo, impl.graph_params[local][row],
                            choice->use_multicast);
    else
      result = tvm_ffi_call(kernel, device, impl.communicators[local],
                            OwnedTensor{inputs[local]}, algo, nullptr, choice->use_multicast);
    outputs.push_back(at::fromDLPack(result.cast<tvm::ffi::Tensor>().ToDLPack()));
  }
#endif
  ++impl.calls;
  return outputs;
}

bool CustomAllReduceV2::has_multicast() const noexcept {
  return impl_->lease ? impl_->lease->workspace->has_multicast() : impl_->multicast != nullptr;
}
bool CustomAllReduceV2::has_pull_plane() const noexcept {return impl_->layout.max_pull_size>0;}
std::int64_t CustomAllReduceV2::max_push_size() const noexcept {return impl_->layout.max_push_size;}
std::int64_t CustomAllReduceV2::max_pull_size() const noexcept {return impl_->layout.max_pull_size;}
bool CustomAllReduceV2::uses_shared_workspace() const noexcept { return impl_->lease.has_value(); }
bool CustomAllReduceV2::reserve_pull_bytes(std::int64_t bytes) {
  auto& impl = *impl_;
  if (!uses_shared_workspace() || impl.closed || !has_multicast() || !has_pull_plane() ||
      !impl.communicators.empty() || impl.lease->workspace->finalized())
    return false;
  bytes = (bytes + 1023) / 1024 * 1024;
  if (bytes <= impl.layout.max_pull_size) return true;
  impl.lease->workspace->request({"dp_row_return", 0, bytes, impl.layout.config.num_pull_blocks});
  impl.layout.max_pull_size = bytes;
  return true;
}
WorkspaceLease CustomAllReduceV2::request_workspace(std::string owner, bool pull_semaphores) {
  if (!uses_shared_workspace() || impl_->closed)
    throw std::logic_error("custom all-reduce has no active shared workspace");
  return impl_->process->workspaces->request({std::move(owner), max_push_size(), 0,
                                             pull_semaphores ? 1 : 0});
}
void CustomAllReduceV2::all_gather_push(void* kernel,const at::Tensor& input,at::Tensor& output) {
  if (impl_->closed) throw std::logic_error("custom all-reduce is closed");
  impl_->init_communicators();
  // Below 8 ranks the push kernel stores to each peer; from 8 it needs multicast.
  if(!impl_->process || (impl_->world_size>=8 && !has_multicast()) || !kernel)
    throw std::invalid_argument("NVLink all-gather requires a process-rank communicator (multicast from 8 ranks) and packaged kernel");
#if defined(QVAC_GRID_ENABLE_FLASHINFER_GDN_AOT)
  (void)tvm_ffi_call(reinterpret_cast<TVMFFISafeCallType>(kernel),input.device(),impl_->communicators.front(),OwnedTensor{input},OwnedTensor{output},nullptr);
#else
  throw std::runtime_error("NVLink all-gather needs TVM FFI support");
#endif
}
void CustomAllReduceV2::moe_finalize_all_reduce_mhc_post(void* kernel, const at::Tensor& out,
    const at::Tensor& gemm2_out, const at::Tensor& permuted_idx,
    const at::Tensor& expert_weights, const at::Tensor& shared_output,
    const at::Tensor& mhc_out, const at::Tensor& residual, const at::Tensor& post,
    const at::Tensor& comb) {
  if (impl_->closed) throw std::logic_error("custom all-reduce is closed");
  if (!kernel || impl_->local_ranks() != 1)
    throw std::invalid_argument("fused MoE all-reduce needs one local rank and a packaged kernel");
  impl_->init_communicators();
#if defined(QVAC_GRID_ENABLE_FLASHINFER_GDN_AOT)
  (void)tvm_ffi_call(reinterpret_cast<TVMFFISafeCallType>(kernel), out.device(),
                     impl_->communicators.front(), out, gemm2_out, permuted_idx, expert_weights,
                     shared_output, mhc_out, residual, post, comb);
#else
  throw std::runtime_error("fused MoE all-reduce needs TVM FFI support");
#endif
}
void CustomAllReduceV2::all_reduce_mhc_post_combine_norm(void* kernel, const at::Tensor& out,
    const at::Tensor& partial, const at::Tensor& permuted_idx, const at::Tensor& weights,
    const at::Tensor& mhc_out, const at::Tensor& residual, const at::Tensor& post,
    const at::Tensor& comb, const at::Tensor& pre, const at::Tensor& norm_weight, double eps,
    const at::Tensor& normalized) {
  if (impl_->closed) throw std::logic_error("custom all-reduce is closed");
  if (!kernel || impl_->local_ranks() != 1)
    throw std::invalid_argument("fused attention all-reduce needs one local rank and a packaged kernel");
  impl_->init_communicators();
#if defined(QVAC_GRID_ENABLE_FLASHINFER_GDN_AOT)
  (void)tvm_ffi_call(reinterpret_cast<TVMFFISafeCallType>(kernel), out.device(),
                     impl_->communicators.front(), out, partial, permuted_idx, weights, nullptr,
                     mhc_out, residual, post, comb, pre, norm_weight, eps, normalized);
#else
  throw std::runtime_error("fused attention all-reduce needs TVM FFI support");
#endif
}
void CustomAllReduceV2::moe_finalize_all_reduce_mhc_post_combine_norm_quant(void* kernel,
    const at::Tensor& out, const at::Tensor& gemm2_out, const at::Tensor& permuted_idx,
    const at::Tensor& expert_weights, const at::Tensor& shared_output, const at::Tensor& mhc_out,
    const at::Tensor& residual, const at::Tensor& post, const at::Tensor& comb, const at::Tensor& pre,
    const at::Tensor& norm_weight, double eps, const at::Tensor& normalized,
    const at::Tensor& quantized, const at::Tensor& scales) {
  if (impl_->closed) throw std::logic_error("custom all-reduce is closed");
  if (!kernel || impl_->local_ranks() != 1)
    throw std::invalid_argument("fused MoE all-reduce needs one local rank and a packaged kernel");
  impl_->init_communicators();
#if defined(QVAC_GRID_ENABLE_FLASHINFER_GDN_AOT)
  (void)tvm_ffi_call(reinterpret_cast<TVMFFISafeCallType>(kernel), out.device(),
                     impl_->communicators.front(), out, gemm2_out, permuted_idx, expert_weights,
                     shared_output, mhc_out, residual, post, comb, pre, norm_weight, eps, normalized,
                     quantized, scales);
#else
  throw std::runtime_error("fused MoE all-reduce needs TVM FFI support");
#endif
}
std::int64_t CustomAllReduceV2::push_blocks() const noexcept {
  return impl_->layout.config.num_push_blocks;
}
bool CustomAllReduceV2::supports_moe_finalize_mhc_post() const noexcept {
#if defined(QVAC_GRID_ENABLE_FLASHINFER_GDN_AOT)
  return impl_->local_ranks() == 1;
#else
  return false;
#endif
}
void CustomAllReduceV2::all_gather_pull(void* kernel,const at::Tensor& input,at::Tensor& output,std::int64_t multicast_output) {
  if (impl_->closed) throw std::logic_error("custom all-reduce is closed");
  impl_->init_communicators();
  if(!impl_->process || !has_multicast() || !has_pull_plane() || !kernel || !multicast_output)
    throw std::invalid_argument("NVLink pull all-gather requires a multicast communicator/output and packaged kernel");
#if defined(QVAC_GRID_ENABLE_FLASHINFER_GDN_AOT)
  (void)tvm_ffi_call(reinterpret_cast<TVMFFISafeCallType>(kernel),input.device(),impl_->communicators.front(),OwnedTensor{input},OwnedTensor{output},nullptr,multicast_output,std::int64_t{0});
#else
  throw std::runtime_error("NVLink all-gather needs TVM FFI support");
#endif
}
void CustomAllReduceV2::all_gather_columns(void* kernel,const std::array<at::Tensor,4>& columns,std::int64_t multicast_output,
                                           std::int64_t output_bytes,std::int64_t by_group) {
  if (impl_->closed) throw std::logic_error("custom all-reduce is closed");
  impl_->init_communicators();
  if(!impl_->process || !has_multicast() || !has_pull_plane() || !kernel || !multicast_output)
    throw std::invalid_argument("NVLink column gather requires a multicast communicator/output and packaged kernel");
#if defined(QVAC_GRID_ENABLE_FLASHINFER_GDN_AOT)
  (void)tvm_ffi_call(reinterpret_cast<TVMFFISafeCallType>(kernel),columns[0].device(),impl_->communicators.front(),
                     OwnedTensor{columns[0]},OwnedTensor{columns[1]},OwnedTensor{columns[2]},OwnedTensor{columns[3]},
                     multicast_output,output_bytes,by_group);
#else
  throw std::runtime_error("NVLink column gather needs TVM FFI support");
#endif
}

std::optional<bool> CustomAllReduceV2::two_shot_pull_multicast(std::int64_t nbytes) const {
  const auto& impl = *impl_;
  if (impl.closed) return std::nullopt;
  const auto choice = custom_all_reduce_v2_pick(impl.layout.config, nbytes, impl.can_use_graph());
  if (!choice || choice->algo != CustomAllReduceV2Algo::TwoShotPull) return std::nullopt;
  return choice->use_multicast;
}
void CustomAllReduceV2::reduce_scatter_two_shot(void* kernel, const at::Tensor& input,
                                                at::Tensor& output, bool multicast, bool exact) {
  if (impl_->closed) throw std::logic_error("custom all-reduce is closed");
  if (!impl_->process || !kernel)
    throw std::invalid_argument("reduce-scatter requires a process-rank communicator and packaged kernel");
  const std::int64_t nbytes = input.numel() * static_cast<std::int64_t>(input.element_size());
  if (exact ? two_shot_pull_multicast(nbytes) != std::optional<bool>(multicast)
            : !multicast || !has_multicast() || nbytes > impl_->layout.max_pull_size)
    throw std::logic_error("reduce-scatter must follow the all-reduce's 2shot_pull choice");
  impl_->init_communicators();
#if defined(QVAC_GRID_ENABLE_FLASHINFER_GDN_AOT)
  (void)tvm_ffi_call(reinterpret_cast<TVMFFISafeCallType>(kernel), input.device(),
                     impl_->communicators.front(), OwnedTensor{input}, OwnedTensor{output}, multicast);
#else
  throw std::runtime_error("reduce-scatter needs TVM FFI support");
#endif
  ++impl_->calls;
}

void CustomAllReduceV2::reduce_scatter_sparse(void* kernel, const at::Tensor& input, at::Tensor& output) {
  if (impl_->closed) throw std::logic_error("custom all-reduce is closed");
  if (!impl_->process || !kernel)
    throw std::invalid_argument("reduce-scatter requires a process-rank communicator and packaged kernel");
  if (static_cast<std::int64_t>(input.nbytes()) + output.size(0) * 8 > impl_->layout.max_pull_size)
    throw std::invalid_argument("sparse reduce-scatter input exceeds the pull plane");
  impl_->init_communicators();
#if defined(QVAC_GRID_ENABLE_FLASHINFER_GDN_AOT)
  (void)tvm_ffi_call(reinterpret_cast<TVMFFISafeCallType>(kernel), input.device(),
                     impl_->communicators.front(), OwnedTensor{input}, OwnedTensor{output});
#else
  throw std::runtime_error("reduce-scatter needs TVM FFI support");
#endif
  ++impl_->calls;
}

void CustomAllReduceV2::reduce_scatter_sparse_by_ids(void* kernel, const at::Tensor& input, at::Tensor& output,
                                                     const at::Tensor& ids, std::int64_t experts_per_rank) {
  if (impl_->closed) throw std::logic_error("custom all-reduce is closed");
  if (!impl_->process || !kernel)
    throw std::invalid_argument("reduce-scatter requires a process-rank communicator and packaged kernel");
  if (static_cast<std::int64_t>(input.nbytes()) > impl_->layout.max_pull_size)
    throw std::invalid_argument("sparse reduce-scatter input exceeds the pull plane");
  impl_->init_communicators();
#if defined(QVAC_GRID_ENABLE_FLASHINFER_GDN_AOT)
  (void)tvm_ffi_call(reinterpret_cast<TVMFFISafeCallType>(kernel), input.device(),
                     impl_->communicators.front(), OwnedTensor{input}, OwnedTensor{output}, OwnedTensor{ids},
                     experts_per_rank);
#else
  throw std::runtime_error("reduce-scatter needs TVM FFI support");
#endif
  ++impl_->calls;
}

void CustomAllReduceV2::reduce_scatter_ring(void* kernel, const at::Tensor& input, at::Tensor& output) {
  if (impl_->closed) throw std::logic_error("custom all-reduce is closed");
  if (!impl_->process || !kernel)
    throw std::invalid_argument("reduce-scatter requires a process-rank communicator and packaged kernel");
  const std::int64_t nbytes = input.numel() * static_cast<std::int64_t>(input.element_size());
  if (nbytes > impl_->layout.max_pull_size)
    throw std::invalid_argument("ring reduce-scatter input exceeds the pull plane");
  impl_->init_communicators();
#if defined(QVAC_GRID_ENABLE_FLASHINFER_GDN_AOT)
  (void)tvm_ffi_call(reinterpret_cast<TVMFFISafeCallType>(kernel), input.device(),
                     impl_->communicators.front(), OwnedTensor{input}, OwnedTensor{output});
#else
  throw std::runtime_error("reduce-scatter needs TVM FFI support");
#endif
  ++impl_->calls;
}

void* CustomAllReduceV2::ring_stage(void* kernel, const at::Device& device, std::int64_t nbytes) {
  if (impl_->closed) throw std::logic_error("custom all-reduce is closed");
  if (!impl_->process || !kernel)
    throw std::invalid_argument("ring stage requires a process-rank communicator and packaged kernel");
  if (nbytes <= 0 || nbytes > impl_->layout.max_pull_size)
    throw std::invalid_argument("ring reduce-scatter input exceeds the pull plane");
  impl_->init_communicators();
#if defined(QVAC_GRID_ENABLE_FLASHINFER_GDN_AOT)
  return reinterpret_cast<void*>(static_cast<std::intptr_t>(
      tvm_ffi_call(reinterpret_cast<TVMFFISafeCallType>(kernel), device, impl_->communicators.front(), nbytes)
          .cast<std::int64_t>()));
#else
  throw std::runtime_error("reduce-scatter needs TVM FFI support");
#endif
}

CustomAllReduceV2::Capture::Capture(CustomAllReduceV2* owner) noexcept : owner_(owner) {
  if (owner_) owner_->impl_->graph_mode_allowed = true;
}

CustomAllReduceV2::Capture::Capture(Capture&& other) noexcept : owner_(other.owner_) {
  other.owner_ = nullptr;
}

CustomAllReduceV2::Capture::~Capture() {
  if (!owner_) return;
  // An unfinished capture never replays.
  owner_->impl_->graph_mode_allowed = false;
  owner_->impl_->graph_inputs.clear();
}

void CustomAllReduceV2::Capture::finish() {
  if (!owner_) return;
  auto& impl = *owner_->impl_;
  owner_ = nullptr;
  impl.graph_mode_allowed = false;
  impl.register_graph_inputs();
}

CustomAllReduceV2::Capture CustomAllReduceV2::capture() {
  if (impl_->closed) throw std::logic_error("custom all-reduce is closed");
  impl_->init_communicators();
  return Capture(this);
}

const CustomAllReduceV2Layout& CustomAllReduceV2::layout() const noexcept {
  return impl_->layout;
}

std::uint64_t CustomAllReduceV2::call_count() const noexcept { return impl_->calls; }

}  // namespace qvac_grid
