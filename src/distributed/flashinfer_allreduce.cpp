#include "qvac_grid/distributed/flashinfer_allreduce.h"
#include "qvac_grid/distributed/flashinfer_allreduce_tuning.h"

#include <c10/cuda/CUDAStream.h>
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <dlpack/dlpack.h>
#include <dlfcn.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/function.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include <unistd.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/un.h>

#include <algorithm>
#include <filesystem>
#include <map>
#include <random>
#include <sstream>

namespace qvac_grid {
namespace {

constexpr std::int64_t kBarrierFlagCount = 256;
static_assert(sizeof(cudaIpcMemHandle_t) == 64);
// flashinfer.comm AllReduceFusionPattern.kARResidualRMSNorm.
constexpr std::int64_t kARResidualRMSNormPattern = 1;

void check_cuda(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    throw std::runtime_error(
        std::string(operation) + ": " + cudaGetErrorString(status));
  }
}

void check_driver(CUresult status, const char* operation) {
  if (status == CUDA_SUCCESS) return;
  const char* text = nullptr;
  (void)cuGetErrorString(status, &text);
  throw std::runtime_error(std::string(operation) + ": " +
                           (text == nullptr ? "CUDA driver error" : text));
}

std::int64_t round_up_16(std::int64_t value) {
  return (value + 15) & ~std::int64_t{15};
}

void* load_symbol(void* module, const char* name) {
  dlerror();
  void* symbol = dlsym(module, name);
  if (const char* error = dlerror(); error != nullptr) {
    throw std::runtime_error(
        std::string("missing FlashInfer all-reduce symbol ") + name +
        ": " + error);
  }
  return symbol;
}

struct DlView {
  std::vector<std::int64_t> shape;
  std::vector<std::int64_t> strides;
  DLTensor tensor{};

  explicit DlView(const at::Tensor& value) {
    shape.assign(value.sizes().begin(), value.sizes().end());
    strides.assign(value.strides().begin(), value.strides().end());
    tensor.data = value.data_ptr();
    tensor.device = {
        value.is_cuda() ? kDLCUDA : kDLCPU,
        static_cast<std::int32_t>(value.is_cuda() ? value.get_device() : 0)};
    tensor.ndim = static_cast<std::int32_t>(value.dim());
    switch (value.scalar_type()) {
      case at::kBFloat16:
        tensor.dtype = {kDLBfloat, 16, 1};
        break;
      case at::kLong:
        tensor.dtype = {kDLInt, 64, 1};
        break;
      case at::kInt:
        tensor.dtype = {kDLInt, 32, 1};
        break;
      default:
        throw std::invalid_argument(
            "unsupported FlashInfer all-reduce TVM-FFI dtype");
    }
    tensor.shape = shape.data();
    tensor.strides = strides.data();
    tensor.byte_offset = 0;
  }

  [[nodiscard]] tvm::ffi::TensorView view() const {
    return tvm::ffi::TensorView(&tensor);
  }
};

class TvmStreamScope final {
 public:
  explicit TvmStreamScope(int device) : device_(device) {
    check_cuda(cudaGetDevice(&previous_device_), "cudaGetDevice(FlashInfer AR)");
    check_cuda(cudaSetDevice(device_), "cudaSetDevice(FlashInfer AR)");
    const auto stream = c10::cuda::getCurrentCUDAStream(device_);
    if (TVMFFIEnvSetStream(
            kDLCUDA, device_, stream.stream(), &previous_stream_) != 0) {
      cudaSetDevice(previous_device_);
      throw std::runtime_error(
          "TVMFFIEnvSetStream failed for FlashInfer all-reduce");
    }
  }

  ~TvmStreamScope() {
    TVMFFIEnvSetStream(kDLCUDA, device_, previous_stream_, nullptr);
    cudaSetDevice(previous_device_);
  }

 private:
  std::int32_t device_;
  int previous_device_{};
  TVMFFIStreamHandle previous_stream_{nullptr};
};

void enable_peer_access(const std::vector<int>& devices) {
  for (int device : devices) {
    check_cuda(cudaSetDevice(device), "cudaSetDevice(peer access)");
    for (int peer : devices) {
      if (peer == device) continue;
      int accessible = 0;
      check_cuda(
          cudaDeviceCanAccessPeer(&accessible, device, peer),
          "cudaDeviceCanAccessPeer");
      if (accessible == 0) {
        throw std::runtime_error(
            "FlashInfer all-reduce requires bidirectional CUDA peer access");
      }
      const cudaError_t status = cudaDeviceEnablePeerAccess(peer, 0);
      if (status == cudaErrorPeerAccessAlreadyEnabled) {
        cudaGetLastError();
      } else {
        check_cuda(status, "cudaDeviceEnablePeerAccess");
      }
    }
  }
}

}  // namespace

struct FlashinferAllreduce::Impl {
  std::vector<int> devices;
  std::int64_t rank{};
  std::int64_t world_size{1};
  std::int64_t max_tokens{};
  std::int64_t hidden_size{};
  std::int64_t lamport_comm_size{};
  std::array<std::int64_t, 3> allocation_sizes{};
  void* module{nullptr};
  void* initialize{nullptr};
  void* allreduce{nullptr};
  std::array<std::vector<at::Tensor>, 3> buffers;
  std::vector<at::Tensor> control_flags;
  std::vector<at::Tensor> workspaces;
  std::array<void*, 3> local_allocations{};
  std::array<std::vector<void*>, 3> imported_allocations;
  std::array<CUdeviceptr, 3> vmm_bases{};
  std::array<std::size_t, 3> vmm_allocation_sizes{};
  std::array<std::vector<CUmemGenericAllocationHandle>, 3> vmm_handles;
  bool symmetric_vmm{};
  std::shared_ptr<FlashinferAllreduceRendezvous> rendezvous;
  bool process_rank_mode{};
  bool shutdown_complete{};
  std::uint64_t calls{};
  // Package per-GPU one-shot limit for the plain all-reduce (MiB), if any.
  std::optional<double> oneshot_max_comm_mib;

  void local_cleanup() noexcept {
    if (shutdown_complete) return;
    for (int device : devices) {
      cudaSetDevice(device);
      cudaDeviceSynchronize();
    }
    workspaces.clear();
    control_flags.clear();
    for (auto& family : imported_allocations) {
      for (void*& pointer : family) {
        if (pointer != nullptr) {
          (void)cudaIpcCloseMemHandle(pointer);
          pointer = nullptr;
        }
      }
    }
    for (void*& pointer : local_allocations) {
      if (pointer != nullptr && !symmetric_vmm) {
        (void)cudaFree(pointer);
        pointer = nullptr;
      }
    }
    if (symmetric_vmm) {
      for (std::size_t family = 0; family < vmm_bases.size(); ++family) {
        if (vmm_bases[family] != 0) {
          const std::size_t total = vmm_allocation_sizes[family] *
              static_cast<std::size_t>(world_size);
          (void)cuMemUnmap(vmm_bases[family], total);
          (void)cuMemAddressFree(vmm_bases[family], total);
          vmm_bases[family] = 0;
        }
        for (auto& handle : vmm_handles[family]) {
          if (handle != 0) (void)cuMemRelease(handle);
          handle = 0;
        }
      }
    }
    if (module != nullptr) {
      (void)dlclose(module);
      module = nullptr;
    }
    shutdown_complete = true;
  }

  ~Impl() { local_cleanup(); }
};

FlashinferAllreduce::FlashinferAllreduce(
    std::string module_path,
    std::vector<int> devices,
    std::int64_t max_tokens,
    std::int64_t hidden_size,
    std::int64_t global_rank,
    std::int64_t world_size,
    std::shared_ptr<FlashinferAllreduceRendezvous> rendezvous)
    : impl_(std::make_unique<Impl>()) {
  const bool process_rank_mode = rendezvous != nullptr;
  if ((!process_rank_mode && devices.empty()) ||
      (process_rank_mode &&
       (devices.size() != 1 || world_size <= 0 || global_rank < 0 ||
        global_rank >= world_size)) ||
      max_tokens <= 0 || hidden_size <= 0) {
    throw std::invalid_argument(
        "FlashInfer TRT-LLM all-reduce requires a positive world size and "
        "dimensions");
  }
  impl_->devices = std::move(devices);
  impl_->rank = process_rank_mode ? global_rank : 0;
  impl_->world_size = process_rank_mode
                          ? world_size
                          : static_cast<std::int64_t>(impl_->devices.size());
  impl_->max_tokens = max_tokens;
  impl_->hidden_size = hidden_size;
  impl_->process_rank_mode = process_rank_mode;
  impl_->rendezvous = std::move(rendezvous);

  int original_device = 0;
  check_cuda(cudaGetDevice(&original_device), "cudaGetDevice(FlashInfer setup)");

  const std::int64_t buffer_size =
      round_up_16(impl_->world_size * max_tokens * hidden_size * 2);
  const std::int64_t flag_size =
      round_up_16(impl_->world_size * kBarrierFlagCount * 4);
  impl_->lamport_comm_size =
      impl_->world_size * max_tokens * hidden_size * 2;
  const std::int64_t lamport_buffer_size =
      round_up_16(impl_->lamport_comm_size * 3);
  impl_->allocation_sizes = {
      buffer_size, flag_size, lamport_buffer_size};

  if (process_rank_mode) {
    for (auto& family : impl_->imported_allocations)
      family.assign(static_cast<std::size_t>(world_size), nullptr);
    FlashinferAllreduceIpcHandles local;
    local.rank = global_rank;
    local.world_size = world_size;
    local.max_tokens = max_tokens;
    local.hidden_size = hidden_size;
    for (std::size_t family = 0; family < local.allocation_sizes.size();
         ++family) {
      local.allocation_sizes[family] =
          static_cast<std::uint64_t>(impl_->allocation_sizes[family]);
    }
    try {
      check_cuda(cudaSetDevice(impl_->devices.front()),
                 "cudaSetDevice(FlashInfer process setup)");
      impl_->module = dlopen(module_path.c_str(), RTLD_NOW | RTLD_LOCAL);
      if (impl_->module == nullptr) {
        throw std::runtime_error(
            std::string(
                "failed to load FlashInfer TRT-LLM communication module: ") +
            dlerror());
      }
      impl_->initialize =
          load_symbol(impl_->module, "__tvm_ffi_trtllm_lamport_initialize");
      impl_->allreduce =
          load_symbol(impl_->module, "__tvm_ffi_trtllm_allreduce_fusion");
      impl_->symmetric_vmm =
          static_cast<bool>(impl_->rendezvous->exchange_fds);
      std::array<int, 3> exported_fds{-1, -1, -1};
      if (impl_->symmetric_vmm) {
        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = impl_->devices.front();
        prop.allocFlags.gpuDirectRDMACapable = 1;
        std::size_t granularity = 0;
        check_driver(cuMemGetAllocationGranularity(
                         &granularity, &prop,
                         CU_MEM_ALLOC_GRANULARITY_RECOMMENDED),
                     "cuMemGetAllocationGranularity(FlashInfer workspace)");
        constexpr std::size_t kSignalPadSize = 2048;
        for (std::size_t family = 0; family < 3; ++family) {
          const std::size_t logical = static_cast<std::size_t>(
              round_up_16(impl_->allocation_sizes[family]));
          const std::size_t allocation =
              ((logical + kSignalPadSize + granularity - 1) / granularity) *
              granularity;
          impl_->vmm_allocation_sizes[family] = allocation;
          local.allocation_sizes[family] = allocation;
          impl_->allocation_sizes[family] =
              static_cast<std::int64_t>(allocation);
          impl_->vmm_handles[family].assign(
              static_cast<std::size_t>(world_size), 0);
          check_driver(cuMemCreate(
                           &impl_->vmm_handles[family]
                                                [static_cast<std::size_t>(global_rank)],
                           allocation, &prop, 0),
                       "cuMemCreate(FlashInfer workspace)");
          check_driver(cuMemExportToShareableHandle(
                           &exported_fds[family],
                           impl_->vmm_handles[family]
                                                [static_cast<std::size_t>(global_rank)],
                           CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0),
                       "cuMemExportToShareableHandle(FlashInfer workspace)");
        }
        const auto peer_fds = impl_->rendezvous->exchange_fds(exported_fds);
        for (int fd : exported_fds) if (fd >= 0) (void)::close(fd);
        if (peer_fds.size() != static_cast<std::size_t>(world_size)) {
          throw std::runtime_error(
              "FlashInfer VMM rendezvous returned an incomplete world");
        }
        for (std::int64_t peer = 0; peer < world_size; ++peer) {
          for (std::size_t family = 0; family < 3; ++family) {
            const int fd = peer_fds[static_cast<std::size_t>(peer)][family];
            if (fd < 0) throw std::runtime_error("invalid FlashInfer VMM fd");
            if (peer != global_rank) {
              check_driver(cuMemImportFromShareableHandle(
                               &impl_->vmm_handles[family]
                                                    [static_cast<std::size_t>(peer)],
                               reinterpret_cast<void*>(static_cast<intptr_t>(fd)),
                               CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR),
                           "cuMemImportFromShareableHandle(FlashInfer workspace)");
            }
            (void)::close(fd);
          }
        }
        CUmemAccessDesc access{};
        access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        access.location.id = impl_->devices.front();
        access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        for (std::size_t family = 0; family < 3; ++family) {
          const std::size_t allocation = impl_->vmm_allocation_sizes[family];
          const std::size_t total = allocation *
              static_cast<std::size_t>(world_size);
          check_driver(cuMemAddressReserve(
                           &impl_->vmm_bases[family], total, granularity, 0, 0),
                       "cuMemAddressReserve(FlashInfer workspace)");
          for (std::int64_t peer = 0; peer < world_size; ++peer) {
            check_driver(cuMemMap(
                             impl_->vmm_bases[family] +
                                 allocation * static_cast<std::size_t>(peer),
                             allocation, 0,
                             impl_->vmm_handles[family]
                                                  [static_cast<std::size_t>(peer)],
                             0),
                         "cuMemMap(FlashInfer workspace)");
          }
          check_driver(cuMemSetAccess(
                           impl_->vmm_bases[family], total, &access, 1),
                       "cuMemSetAccess(FlashInfer workspace)");
          impl_->local_allocations[family] = reinterpret_cast<void*>(
              impl_->vmm_bases[family] +
              allocation * static_cast<std::size_t>(global_rank));
        }
      } else {
        for (std::size_t family = 0; family < impl_->local_allocations.size();
             ++family) {
          check_cuda(
              cudaMalloc(&impl_->local_allocations[family],
                         static_cast<std::size_t>(impl_->allocation_sizes[family])),
              "cudaMalloc(FlashInfer IPC workspace)");
        }
      }
      check_cuda(
          cudaMemset(impl_->local_allocations[1], 0,
                     static_cast<std::size_t>(impl_->allocation_sizes[1])),
          "cudaMemset(FlashInfer flags)");
      {
        TvmStreamScope stream(impl_->devices.front());
        const DLDataType half_dtype{kDLFloat, 16, 1};
        tvm::ffi::Function::InvokeExternC(
            nullptr,
            reinterpret_cast<TVMFFISafeCallType>(impl_->initialize),
            reinterpret_cast<std::int64_t>(impl_->local_allocations[2]),
            lamport_buffer_size / 2, half_dtype);
      }
      check_cuda(cudaDeviceSynchronize(),
                 "cudaDeviceSynchronize(FlashInfer local setup)");
      for (std::size_t family = 0;
           !impl_->symmetric_vmm && family < local.handles.size(); ++family) {
        cudaIpcMemHandle_t handle{};
        check_cuda(cudaIpcGetMemHandle(
                       &handle, impl_->local_allocations[family]),
                   "cudaIpcGetMemHandle(FlashInfer workspace)");
        const auto* begin = reinterpret_cast<const std::byte*>(&handle);
        local.handles[family].assign(begin, begin + sizeof(handle));
      }
      local.available = true;
    } catch (const std::exception& error) {
      local.error = error.what();
    } catch (...) {
      local.error = "non-standard FlashInfer local setup failure";
    }

    std::vector<FlashinferAllreduceIpcHandles> ranks;
    try {
      ranks = impl_->rendezvous->exchange_handles(local);
    } catch (...) {
      impl_->local_cleanup();
      throw;
    }
    std::string mapping_error;
    bool mapped = local.available &&
                  ranks.size() == static_cast<std::size_t>(world_size);
    if (!local.available) {
      mapping_error = local.error;
    } else if (ranks.size() != static_cast<std::size_t>(world_size)) {
      mapping_error = "FlashInfer rendezvous returned an incomplete world";
    }
    try {
      if (mapped) {
        std::vector<bool> observed(static_cast<std::size_t>(world_size), false);
        for (const auto& peer : ranks) {
          if (peer.rank < 0 || peer.rank >= world_size ||
              observed[static_cast<std::size_t>(peer.rank)] ||
              peer.world_size != world_size || peer.max_tokens != max_tokens ||
              peer.hidden_size != hidden_size ||
              peer.allocation_sizes != local.allocation_sizes) {
            throw std::runtime_error(
                "FlashInfer IPC rank topology or workspace mismatch");
          }
          observed[static_cast<std::size_t>(peer.rank)] = true;
          if (!peer.available) {
            throw std::runtime_error("rank " + std::to_string(peer.rank) +
                                     " FlashInfer setup failed: " +
                                     peer.error);
          }
          if (peer.rank == global_rank || impl_->symmetric_vmm) continue;
          for (std::size_t family = 0; family < peer.handles.size(); ++family) {
            if (peer.handles[family].size() != sizeof(cudaIpcMemHandle_t)) {
              throw std::runtime_error(
                  "FlashInfer IPC handle has an invalid byte length");
            }
            cudaIpcMemHandle_t handle{};
            std::memcpy(&handle, peer.handles[family].data(), sizeof(handle));
            check_cuda(
                cudaIpcOpenMemHandle(
                    &impl_->imported_allocations[family]
                                                [static_cast<std::size_t>(
                                                    peer.rank)],
                    handle, cudaIpcMemLazyEnablePeerAccess),
                "cudaIpcOpenMemHandle(FlashInfer workspace)");
          }
        }
        impl_->control_flags.push_back(
            at::tensor(
                std::vector<std::int32_t>{
                    0, 0, 0,
                    static_cast<std::int32_t>(impl_->lamport_comm_size), 0},
                at::TensorOptions().dtype(at::kInt))
                .to(at::Device(at::kCUDA, impl_->devices.front())));
        std::vector<std::int64_t> pointers;
        pointers.reserve(3 * static_cast<std::size_t>(world_size) + 1);
        for (std::size_t family = 0; family < 3; ++family) {
          for (std::int64_t rank = 0; rank < world_size; ++rank) {
            void* pointer = nullptr;
            if (impl_->symmetric_vmm) {
              pointer = reinterpret_cast<void*>(
                  impl_->vmm_bases[family] +
                  impl_->vmm_allocation_sizes[family] *
                      static_cast<std::size_t>(rank));
            } else {
              pointer = rank == global_rank ? impl_->local_allocations[family]
                  : impl_->imported_allocations[family]
                                               [static_cast<std::size_t>(rank)];
            }
            pointers.push_back(reinterpret_cast<std::int64_t>(pointer));
          }
        }
        pointers.push_back(reinterpret_cast<std::int64_t>(
            impl_->control_flags.front().data_ptr()));
        impl_->workspaces.push_back(
            at::tensor(pointers, at::TensorOptions().dtype(at::kLong))
                .to(at::Device(at::kCUDA, impl_->devices.front())));
        check_cuda(cudaDeviceSynchronize(),
                   "cudaDeviceSynchronize(FlashInfer mapped setup)");
      }
    } catch (const std::exception& error) {
      mapped = false;
      mapping_error = error.what();
    } catch (...) {
      mapped = false;
      mapping_error = "non-standard FlashInfer IPC mapping failure";
    }
    try {
      impl_->rendezvous->commit_mapping(mapped, mapping_error);
    } catch (...) {
      impl_->local_cleanup();
      throw;
    }
    if (!mapped) {
      impl_->local_cleanup();
      throw std::runtime_error(mapping_error);
    }
    check_cuda(cudaSetDevice(original_device),
               "cudaSetDevice(FlashInfer restore)");
    return;
  }

  impl_->module = dlopen(module_path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (impl_->module == nullptr) {
    throw std::runtime_error(
        std::string("failed to load FlashInfer TRT-LLM communication module: ") +
        dlerror());
  }
  impl_->initialize =
      load_symbol(impl_->module, "__tvm_ffi_trtllm_lamport_initialize");
  impl_->allreduce =
      load_symbol(impl_->module, "__tvm_ffi_trtllm_allreduce_fusion");
  enable_peer_access(impl_->devices);

  for (std::size_t family = 0; family < impl_->buffers.size(); ++family) {
    impl_->buffers[family].reserve(impl_->devices.size());
    for (int device : impl_->devices) {
      impl_->buffers[family].push_back(at::empty(
          {impl_->allocation_sizes[family]},
          at::TensorOptions()
              .device(at::Device(at::kCUDA, device))
              .dtype(at::kByte)));
    }
  }

  impl_->control_flags.reserve(impl_->devices.size());
  impl_->workspaces.reserve(impl_->devices.size());
  for (std::size_t rank = 0; rank < impl_->devices.size(); ++rank) {
    const int device = impl_->devices[rank];
    check_cuda(cudaSetDevice(device), "cudaSetDevice(FlashInfer workspace)");
    impl_->buffers[1][rank].zero_();
    {
      TvmStreamScope stream(device);
      const DLDataType half_dtype{kDLFloat, 16, 1};
      tvm::ffi::Function::InvokeExternC(
          nullptr,
          reinterpret_cast<TVMFFISafeCallType>(impl_->initialize),
          reinterpret_cast<std::int64_t>(
              impl_->buffers[2][rank].data_ptr()),
          lamport_buffer_size / 2,
          half_dtype);
    }
    impl_->control_flags.push_back(
        at::tensor(
            std::vector<std::int32_t>{
                0,
                0,
                0,
                static_cast<std::int32_t>(impl_->lamport_comm_size),
                0},
            at::TensorOptions().dtype(at::kInt))
            .to(at::Device(at::kCUDA, device)));

    std::vector<std::int64_t> pointers;
    pointers.reserve(3 * impl_->devices.size() + 1);
    for (const auto& family : impl_->buffers) {
      for (const at::Tensor& buffer : family) {
        pointers.push_back(
            reinterpret_cast<std::int64_t>(buffer.data_ptr()));
      }
    }
    pointers.push_back(reinterpret_cast<std::int64_t>(
        impl_->control_flags.back().data_ptr()));
    impl_->workspaces.push_back(
        at::tensor(pointers, at::TensorOptions().dtype(at::kLong))
            .to(at::Device(at::kCUDA, device)));
  }
  for (int device : impl_->devices) {
    check_cuda(cudaSetDevice(device), "cudaSetDevice(FlashInfer setup sync)");
    check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize(FlashInfer setup)");
  }
  check_cuda(cudaSetDevice(original_device), "cudaSetDevice(FlashInfer restore)");
}

FlashinferAllreduce::~FlashinferAllreduce() = default;

void FlashinferAllreduce::shutdown() {
  if (impl_->shutdown_complete) return;
  if (!impl_->process_rank_mode) {
    impl_->local_cleanup();
    return;
  }
  check_cuda(cudaSetDevice(impl_->devices.front()),
             "cudaSetDevice(FlashInfer shutdown)");
  check_cuda(cudaDeviceSynchronize(),
             "cudaDeviceSynchronize(FlashInfer quiesce)");
  impl_->rendezvous->barrier(FlashinferAllreduceIpcPhase::Quiesced);
  impl_->workspaces.clear();
  impl_->control_flags.clear();
  for (auto& family : impl_->imported_allocations) {
    for (void*& pointer : family) {
      if (pointer != nullptr) {
        check_cuda(cudaIpcCloseMemHandle(pointer),
                   "cudaIpcCloseMemHandle(FlashInfer workspace)");
        pointer = nullptr;
      }
    }
  }
  impl_->rendezvous->barrier(FlashinferAllreduceIpcPhase::Closed);
  for (void*& pointer : impl_->local_allocations) {
    if (pointer != nullptr && !impl_->symmetric_vmm) {
      check_cuda(cudaFree(pointer), "cudaFree(FlashInfer workspace)");
      pointer = nullptr;
    }
  }
  if (impl_->symmetric_vmm) {
    for (std::size_t family = 0; family < impl_->vmm_bases.size(); ++family) {
      const std::size_t total = impl_->vmm_allocation_sizes[family] *
          static_cast<std::size_t>(impl_->world_size);
      if (impl_->vmm_bases[family] != 0) {
        check_driver(cuMemUnmap(impl_->vmm_bases[family], total),
                     "cuMemUnmap(FlashInfer workspace)");
        check_driver(cuMemAddressFree(impl_->vmm_bases[family], total),
                     "cuMemAddressFree(FlashInfer workspace)");
        impl_->vmm_bases[family] = 0;
      }
      for (auto& handle : impl_->vmm_handles[family]) {
        if (handle != 0) {
          check_driver(cuMemRelease(handle),
                       "cuMemRelease(FlashInfer workspace)");
          handle = 0;
        }
      }
    }
  }
  if (impl_->module != nullptr) {
    if (dlclose(impl_->module) != 0) {
      throw std::runtime_error(std::string("dlclose(FlashInfer module): ") +
                               dlerror());
    }
    impl_->module = nullptr;
  }
  impl_->shutdown_complete = true;
}

bool FlashinferAllreduce::can_run(
    const std::vector<at::Tensor>& inputs) const {
  if (inputs.size() != impl_->devices.size()) return false;
  for (std::size_t rank = 0; rank < inputs.size(); ++rank) {
    const at::Tensor& input = inputs[rank];
    if (!input.is_cuda() || !input.is_contiguous() || input.dim() != 2 ||
        input.scalar_type() != at::kBFloat16 ||
        input.device().index() != impl_->devices[rank] ||
        input.size(0) <= 0 || input.size(0) > impl_->max_tokens ||
        input.size(1) != impl_->hidden_size) {
      return false;
    }
  }
  return true;
}

std::vector<at::Tensor> FlashinferAllreduce::all_reduce(
    const std::vector<at::Tensor>& inputs) {
  if (!can_run(inputs)) {
    throw std::invalid_argument(
        "input shape is outside the FlashInfer all-reduce workspace");
  }
  std::vector<at::Tensor> outputs;
  outputs.reserve(inputs.size());
  for (const at::Tensor& input : inputs) outputs.push_back(at::empty_like(input));

  const std::int64_t token_num = inputs.front().size(0);
  // FlashInfer's size heuristic picks one- or two-shot; a package's per-GPU
  // limit replaces its threshold here only (both sum ranks 0..N-1 in fp32,
  // bitwise identical).
  const bool use_oneshot = flashinfer_use_oneshot(
      token_num, impl_->hidden_size, impl_->world_size, impl_->oneshot_max_comm_mib);
  for (std::size_t rank = 0; rank < inputs.size(); ++rank) {
    const at::Tensor input_flat = inputs[rank].flatten();
    const at::Tensor output_flat = outputs[rank].flatten();
    DlView input_view(input_flat);
    DlView output_view(output_flat);
    DlView workspace_view(impl_->workspaces[rank]);
    TvmStreamScope stream(impl_->devices[rank]);
    tvm::ffi::Function::InvokeExternC(
        nullptr,
        reinterpret_cast<TVMFFISafeCallType>(impl_->allreduce),
        input_view.view(),
        impl_->world_size,
        impl_->process_rank_mode ? impl_->rank
                                 : static_cast<std::int64_t>(rank),
        token_num,
        impl_->hidden_size,
        workspace_view.view(),
        true,
        use_oneshot,
        false,
        true,
        std::int64_t{0},
        output_view.view(),
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr);
  }
  ++impl_->calls;
  return outputs;
}

std::pair<std::vector<at::Tensor>, std::vector<at::Tensor>>
FlashinferAllreduce::all_reduce_residual_rmsnorm(
    const std::vector<at::Tensor>& inputs,
    const std::vector<at::Tensor>& residuals,
    const std::vector<at::Tensor>& gammas, double eps) {
  if (!can_run(inputs) || residuals.size() != inputs.size() ||
      gammas.size() != inputs.size()) {
    throw std::invalid_argument(
        "input shape is outside the FlashInfer all-reduce workspace");
  }
  for (std::size_t rank = 0; rank < inputs.size(); ++rank) {
    const at::Tensor& residual = residuals[rank];
    const at::Tensor& gamma = gammas[rank];
    if (!residual.is_contiguous() || residual.sizes() != inputs[rank].sizes() ||
        residual.scalar_type() != at::kBFloat16 ||
        residual.device() != inputs[rank].device() || !gamma.is_contiguous() ||
        gamma.dim() != 1 || gamma.size(0) != impl_->hidden_size ||
        gamma.scalar_type() != at::kBFloat16 || gamma.device() != inputs[rank].device()) {
      throw std::invalid_argument(
          "FlashInfer all-reduce residual RMSNorm needs a contiguous bf16 residual "
          "like the input and a contiguous bf16 [hidden] weight on its device");
    }
  }
  const std::int64_t token_num = inputs.front().size(0);
  const bool use_oneshot = flashinfer_use_oneshot(
      token_num, impl_->hidden_size, impl_->world_size);
  std::vector<at::Tensor> norm_out, residual_out;
  norm_out.reserve(inputs.size());
  residual_out.reserve(inputs.size());
  for (std::size_t rank = 0; rank < inputs.size(); ++rank) {
    norm_out.push_back(at::empty_like(inputs[rank]));
    residual_out.push_back(at::empty_like(residuals[rank]));
    // allreduce_fusion allocates allreduce_out for every non-dynamic-FP8
    // pattern and hands it to the kernel.
    const at::Tensor allreduce_out = at::empty_like(inputs[rank]);
    const at::Tensor input_flat = inputs[rank].flatten();
    const at::Tensor allreduce_out_flat = allreduce_out.flatten();
    const at::Tensor residual_in_flat = residuals[rank].flatten();
    const at::Tensor residual_out_flat = residual_out.back().flatten();
    const at::Tensor norm_out_flat = norm_out.back().flatten();
    DlView input_view(input_flat);
    DlView allreduce_out_view(allreduce_out_flat);
    DlView residual_in_view(residual_in_flat);
    DlView residual_out_view(residual_out_flat);
    DlView norm_out_view(norm_out_flat);
    DlView gamma_view(gammas[rank]);
    DlView workspace_view(impl_->workspaces[rank]);
    TvmStreamScope stream(impl_->devices[rank]);
    // trtllm_allreduce_fusion(allreduce_in, world_size, world_rank,
    // token_num, hidden_dim, workspace_ptrs, launch_with_pdl, use_oneshot,
    // trigger_completion_at_end, fp32_acc, pattern_code, allreduce_out,
    // residual_in, residual_out, norm_out, quant_out, scale_out, rms_gamma,
    // rms_eps, scale_factor, layout_code, block_quant_group_size,
    // weight_bias), with launch_with_pdl=True,
    // trigger_completion_at_end=False, fp32_acc=True, weight_bias=0.0.
    tvm::ffi::Function::InvokeExternC(
        nullptr,
        reinterpret_cast<TVMFFISafeCallType>(impl_->allreduce),
        input_view.view(),
        impl_->world_size,
        impl_->process_rank_mode ? impl_->rank
                                 : static_cast<std::int64_t>(rank),
        token_num,
        impl_->hidden_size,
        workspace_view.view(),
        true,
        use_oneshot,
        false,
        true,
        kARResidualRMSNormPattern,
        allreduce_out_view.view(),
        residual_in_view.view(),
        residual_out_view.view(),
        norm_out_view.view(),
        nullptr,
        nullptr,
        gamma_view.view(),
        eps,
        nullptr,
        nullptr,
        nullptr,
        0.0);
  }
  ++impl_->calls;
  return {std::move(norm_out), std::move(residual_out)};
}

void FlashinferAllreduce::set_oneshot_max_comm_mib(double limit) {
  if (!(limit > 0)) throw std::invalid_argument("FlashInfer one-shot limit must be positive");
  impl_->oneshot_max_comm_mib = limit;
}

std::uint64_t FlashinferAllreduce::call_count() const {
  return impl_->calls;
}

// ---- MNNVL all-reduce fusion ----------------------------------------------
namespace {

// flashinfer.comm.trtllm_mnnvl_ar (0.7.2).
constexpr std::int64_t kMnnvlOneShotThreshold = 64 * 1024 * 8 * 2;
constexpr std::int64_t kMnnvlLamportBuffers = 3;
// TWOSHOT_NUM_STAGES * PACKED_ALIGNMENT_BYTES.
constexpr std::int64_t kMnnvlBufferAlignment = 2 * 16;
// flashinfer.comm.mnnvl.SIGNAL_PAD_SIZE.
constexpr std::size_t kMnnvlSignalPadSize = 2048;

std::int64_t round_up_to(std::int64_t value, std::int64_t granularity) {
  return (value + granularity - 1) / granularity * granularity;
}

// MNNVLAllreduceFusionStrategy.select_strategy for bf16.
bool mnnvl_use_oneshot(std::int64_t tp, std::int64_t tokens, std::int64_t hidden) {
  return tokens * hidden * tp * 2 <= kMnnvlOneShotThreshold;
}

// MNNVLAllReduceFusionWorkspace.get_required_buffer_size_bytes for bf16.
std::int64_t mnnvl_required_bytes(std::int64_t tp, std::int64_t tokens, std::int64_t hidden,
                                  bool oneshot) {
  if (oneshot) return tokens * hidden * tp * 2;
  return 2 * ((tokens + tp - 1) / tp) * tp * hidden * 2;
}

// AF_UNIX SOCK_DGRAM SCM_RIGHTS descriptor transport, as
// flashinfer.comm.fd_exchange; the socket paths ride the worker rendezvous.
class FdExchange final {
 public:
  // `unprepared`: why this rank cannot take part, if it cannot. Every rank
  // enters the exchange either way, so all of them throw together.
  FdExchange(std::int64_t rank, std::int64_t world_size,
             FlashinferAllreduceRendezvous& rendezvous, std::string unprepared)
      : rank_(rank) {
    // The destructor does not run for a constructor that throws.
    try {
      if (unprepared.empty()) {
        try {
          bind_socket();
        } catch (const std::exception& error) {
          unprepared = error.what();
        }
      }
      exchange_paths(world_size, rendezvous, unprepared);
    } catch (...) {
      release();
      throw;
    }
  }

  ~FdExchange() { release(); }

  FdExchange(const FdExchange&) = delete;
  FdExchange& operator=(const FdExchange&) = delete;

  void send(std::int64_t peer, std::int32_t tag, int fd) {
    std::array<std::int32_t, 2> payload{tag, static_cast<std::int32_t>(rank_)};
    iovec io{payload.data(), sizeof(payload)};
    alignas(cmsghdr) char control[CMSG_SPACE(sizeof(int))]{};
    sockaddr_un address = make_address(peers_.at(static_cast<std::size_t>(peer)));
    msghdr message{};
    message.msg_name = &address;
    message.msg_namelen = sizeof(address);
    message.msg_iov = &io;
    message.msg_iovlen = 1;
    message.msg_control = control;
    message.msg_controllen = sizeof(control);
    cmsghdr* header = CMSG_FIRSTHDR(&message);
    header->cmsg_level = SOL_SOCKET;
    header->cmsg_type = SCM_RIGHTS;
    header->cmsg_len = CMSG_LEN(sizeof(int));
    std::memcpy(CMSG_DATA(header), &fd, sizeof(int));
    if (::sendmsg(socket_, &message, 0) != static_cast<ssize_t>(sizeof(payload)))
      throw std::runtime_error("MNNVL fd exchange: sendmsg failed");
  }

  // The descriptor `peer` sent with `tag`; the caller owns it.
  int receive(std::int64_t peer, std::int32_t tag) {
    const auto key = std::make_pair(tag, static_cast<std::int32_t>(peer));
    for (;;) {
      if (auto found = stash_.find(key); found != stash_.end()) {
        const int fd = found->second;
        stash_.erase(found);
        return fd;
      }
      std::array<std::int32_t, 2> payload{};
      iovec io{payload.data(), sizeof(payload)};
      alignas(cmsghdr) char control[CMSG_SPACE(sizeof(int))]{};
      msghdr message{};
      message.msg_iov = &io;
      message.msg_iovlen = 1;
      message.msg_control = control;
      message.msg_controllen = sizeof(control);
      if (::recvmsg(socket_, &message, 0) != static_cast<ssize_t>(sizeof(payload)))
        throw std::runtime_error("MNNVL fd exchange: recvmsg failed or timed out");
      cmsghdr* header = CMSG_FIRSTHDR(&message);
      if (!header || header->cmsg_level != SOL_SOCKET || header->cmsg_type != SCM_RIGHTS)
        throw std::runtime_error("MNNVL fd exchange: message carries no descriptor");
      int fd = -1;
      std::memcpy(&fd, CMSG_DATA(header), sizeof(int));
      stash_[std::make_pair(payload[0], payload[1])] = fd;
    }
  }

 private:
  void bind_socket() {
    std::random_device random;
    std::ostringstream name;
    name << "qvac-mnnvl-" << ::getpid() << '-' << std::hex << random() << '-' << rank_;
    path_ = (std::filesystem::temp_directory_path() / name.str()).string();
    socket_ = ::socket(AF_UNIX, SOCK_DGRAM, 0);
    if (socket_ < 0) throw std::runtime_error("MNNVL fd exchange: socket() failed");
    const sockaddr_un address = make_address(path_);
    if (::bind(socket_, reinterpret_cast<const sockaddr*>(&address), sizeof(address)) != 0)
      throw std::runtime_error("MNNVL fd exchange: bind(" + path_ + ") failed");
    timeval timeout{120, 0};
    (void)::setsockopt(socket_, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
    if (path_.size() >= kHandleBytes)
      throw std::runtime_error("MNNVL fd exchange: socket path too long for the rendezvous");
  }

  void exchange_paths(std::int64_t world_size, FlashinferAllreduceRendezvous& rendezvous,
                      const std::string& unprepared) {
    // All-gather the bound paths: every peer socket exists once this returns.
    // The rendezvous carries cudaIpc-shaped records (three 64-byte handles
    // sized for a 1-token, 1-wide workspace); the path rides handle 0.
    FlashinferAllreduceIpcHandles local;
    local.rank = rank_;
    local.world_size = world_size;
    local.max_tokens = 1;
    local.hidden_size = 1;
    const auto world = static_cast<std::uint64_t>(world_size);
    local.allocation_sizes = {(2 * world + 15) & ~std::uint64_t{15},
                              (world * 256 * 4 + 15) & ~std::uint64_t{15},
                              (6 * world + 15) & ~std::uint64_t{15}};
    local.available = unprepared.empty();
    local.error = unprepared;
    for (auto& handle : local.handles) handle.assign(kHandleBytes, std::byte{0});
    if (local.available) std::memcpy(local.handles[0].data(), path_.data(), path_.size());
    const auto ranks = rendezvous.exchange_handles(local);
    if (ranks.size() != static_cast<std::size_t>(world_size))
      throw std::runtime_error("MNNVL fd exchange: incomplete rendezvous");
    for (const auto& peer : ranks)
      if (!peer.available)
        throw std::runtime_error("MNNVL setup failed on rank " + std::to_string(peer.rank) + ": " + peer.error);
    peers_.resize(static_cast<std::size_t>(world_size));
    for (const auto& peer : ranks) {
      if (peer.rank < 0 || peer.rank >= world_size || peer.handles[0].size() != kHandleBytes)
        throw std::runtime_error("MNNVL fd exchange: invalid peer record");
      const auto* text = reinterpret_cast<const char*>(peer.handles[0].data());
      peers_[static_cast<std::size_t>(peer.rank)].assign(text, ::strnlen(text, kHandleBytes));
    }
  }

  void release() noexcept {
    if (socket_ >= 0) ::close(std::exchange(socket_, -1));
    std::error_code ignored;
    std::filesystem::remove(path_, ignored);
    for (auto& entry : stash_) ::close(entry.second);
    stash_.clear();
  }

  static sockaddr_un make_address(const std::string& path) {
    sockaddr_un address{};
    address.sun_family = AF_UNIX;
    if (path.size() >= sizeof(address.sun_path))
      throw std::runtime_error("MNNVL fd exchange: socket path too long");
    std::memcpy(address.sun_path, path.data(), path.size());
    return address;
  }

  static constexpr std::size_t kHandleBytes = sizeof(cudaIpcMemHandle_t);
  std::int64_t rank_;
  std::string path_;
  int socket_{-1};
  std::vector<std::string> peers_;
  std::map<std::pair<std::int32_t, std::int32_t>, int> stash_;
};

}  // namespace

struct FlashinferMnnvlAllreduce::Impl {
  int device{};
  std::int64_t rank{};
  std::int64_t world_size{};
  std::int64_t max_tokens{};
  std::int64_t hidden_size{};
  std::int64_t buffer_size_bytes{};
  std::size_t allocation_size{};
  void* module{nullptr};
  void* fusion{nullptr};
  std::vector<CUmemGenericAllocationHandle> uc_handles;
  CUmemGenericAllocationHandle mc_handle{0};
  CUdeviceptr uc_base{0};
  std::size_t uc_mapped{0};
  CUdeviceptr mc_ptr{0};
  bool mc_mapped{false};
  bool mc_bound{false};
  at::Tensor uc_ptrs_dev;
  at::Tensor buffer_flags;
  std::uint64_t calls{};

  ~Impl() {
    cudaSetDevice(device);
    cudaDeviceSynchronize();
    uc_ptrs_dev = at::Tensor();
    buffer_flags = at::Tensor();
    if (mc_bound) {
      CUdevice cu_device{};
      if (cuDeviceGet(&cu_device, device) == CUDA_SUCCESS)
        (void)cuMulticastUnbind(mc_handle, cu_device, 0, allocation_size);
    }
    if (mc_mapped) (void)cuMemUnmap(mc_ptr, allocation_size);
    if (mc_ptr) (void)cuMemAddressFree(mc_ptr, allocation_size);
    for (std::size_t peer = 0; peer < uc_mapped; ++peer)
      (void)cuMemUnmap(uc_base + allocation_size * peer, allocation_size);
    if (uc_base) (void)cuMemAddressFree(uc_base, allocation_size * uc_handles.size());
    for (auto handle : uc_handles)
      if (handle) (void)cuMemRelease(handle);
    if (mc_handle) (void)cuMemRelease(mc_handle);
    if (module) (void)dlclose(module);
  }
};

bool FlashinferMnnvlAllreduce::multicast_supported(int device) {
  CUdevice handle{};
  int supported = 0;
  if (cuDeviceGet(&handle, device) != CUDA_SUCCESS) return false;
  if (cuDeviceGetAttribute(&supported, CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED, handle) !=
      CUDA_SUCCESS)
    return false;
  return supported != 0;
}

FlashinferMnnvlAllreduce::FlashinferMnnvlAllreduce(
    std::string module_path, int device, std::int64_t rank, std::int64_t world_size,
    std::int64_t max_tokens, std::int64_t hidden_size,
    std::shared_ptr<FlashinferAllreduceRendezvous> rendezvous)
    : impl_(std::make_unique<Impl>()) {
  if (!rendezvous || !rendezvous->exchange_handles || !rendezvous->commit_mapping ||
      world_size < 2 || world_size > 64 || rank < 0 || rank >= world_size || max_tokens <= 0 ||
      hidden_size <= 0 || hidden_size % 8 != 0)
    throw std::invalid_argument(
        "FlashInfer MNNVL all-reduce needs a worker rendezvous, 2..64 ranks and a bf16 hidden "
        "size divisible by 8");
  auto& m = *impl_;
  m.device = device;
  m.rank = rank;
  m.world_size = world_size;
  m.max_tokens = max_tokens;
  m.hidden_size = hidden_size;
  int original_device = 0;
  check_cuda(cudaGetDevice(&original_device), "cudaGetDevice(MNNVL setup)");
  check_cuda(cudaSetDevice(device), "cudaSetDevice(MNNVL setup)");
  check_cuda(cudaFree(nullptr), "cudaFree(MNNVL context)");

  std::string error;
  try {
    CUmemAllocationProp prop{};
    CUmulticastObjectProp mc_prop{};
    std::int64_t requested = 0;
    std::size_t size = 0, mc_granularity = 0;
    std::string unprepared;
    try {
      if (!multicast_supported(device))
        throw std::runtime_error("FlashInfer MNNVL all-reduce requires NVLink multicast");
      m.module = dlopen(module_path.c_str(), RTLD_NOW | RTLD_LOCAL);
      if (!m.module)
        throw std::runtime_error(std::string("failed to load FlashInfer MNNVL module: ") +
                                 dlerror());
      m.fusion = load_symbol(m.module, "__tvm_ffi_trtllm_mnnvl_allreduce_fusion");

      // MNNVLAllReduceFusionWorkspace.__init__ sizing (no buffer override).
      const std::int64_t oneshot_tokens =
          std::min(kMnnvlOneShotThreshold / (world_size * 2 * hidden_size), max_tokens);
      std::int64_t buffer_bytes =
          std::max(mnnvl_required_bytes(world_size, oneshot_tokens, hidden_size, true),
                   mnnvl_required_bytes(world_size, max_tokens, hidden_size, false));
      buffer_bytes = round_up_to(buffer_bytes, kMnnvlBufferAlignment);
      requested = buffer_bytes * kMnnvlLamportBuffers;

      // SymmDeviceMemory._get_allocation_prop with POSIX fd handles.
      prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
      prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
      prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
      prop.location.id = device;
      prop.allocFlags.gpuDirectRDMACapable = 1;
      std::size_t granularity = 0;
      check_driver(cuMemGetAllocationGranularity(&granularity, &prop,
                                                 CU_MEM_ALLOC_GRANULARITY_RECOMMENDED),
                   "cuMemGetAllocationGranularity(MNNVL)");
      size = static_cast<std::size_t>(
          round_up_to(requested + static_cast<std::int64_t>(kMnnvlSignalPadSize),
                      static_cast<std::int64_t>(granularity)));
      mc_prop.numDevices = static_cast<unsigned int>(world_size);
      mc_prop.size = size;
      mc_prop.handleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
      check_driver(cuMulticastGetGranularity(&mc_granularity, &mc_prop,
                                             CU_MULTICAST_GRANULARITY_RECOMMENDED),
                   "cuMulticastGetGranularity(MNNVL)");
      size = static_cast<std::size_t>(round_up_to(static_cast<std::int64_t>(size),
                                                  static_cast<std::int64_t>(mc_granularity)));
      mc_prop.size = size;
      m.allocation_size = size;
    } catch (const std::exception& failure) {
      unprepared = failure.what();
    }

    FdExchange exchange(rank, world_size, *rendezvous, unprepared);
    // _allocate_unicast_buffers.
    const auto self = static_cast<std::size_t>(rank);
    m.uc_handles.assign(static_cast<std::size_t>(world_size), 0);
    check_driver(cuMemCreate(&m.uc_handles[self], size, &prop, 0), "cuMemCreate(MNNVL)");
    int local_fd = -1;
    check_driver(cuMemExportToShareableHandle(&local_fd, m.uc_handles[self],
                                              CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0),
                 "cuMemExportToShareableHandle(MNNVL)");
    try {
      for (std::int64_t peer = 0; peer < world_size; ++peer)
        if (peer != rank) exchange.send(peer, 1, local_fd);
    } catch (...) {
      ::close(local_fd);
      throw;
    }
    ::close(local_fd);
    for (std::int64_t peer = 0; peer < world_size; ++peer) {
      if (peer == rank) continue;
      const int fd = exchange.receive(peer, 1);
      const CUresult status = cuMemImportFromShareableHandle(
          &m.uc_handles[static_cast<std::size_t>(peer)],
          reinterpret_cast<void*>(static_cast<std::intptr_t>(fd)),
          CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR);
      ::close(fd);
      check_driver(status, "cuMemImportFromShareableHandle(MNNVL)");
    }
    const std::size_t total = size * static_cast<std::size_t>(world_size);
    check_driver(cuMemAddressReserve(&m.uc_base, total, mc_granularity, 0, 0),
                 "cuMemAddressReserve(MNNVL unicast)");
    for (std::int64_t peer = 0; peer < world_size; ++peer) {
      check_driver(cuMemMap(m.uc_base + size * static_cast<std::size_t>(peer), size, 0,
                            m.uc_handles[static_cast<std::size_t>(peer)], 0),
                   "cuMemMap(MNNVL unicast)");
      m.uc_mapped = static_cast<std::size_t>(peer) + 1;
    }
    CUmemAccessDesc access{};
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id = device;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    check_driver(cuMemSetAccess(m.uc_base, total, &access, 1), "cuMemSetAccess(MNNVL unicast)");

    // _setup_multicast: rank 0 creates the object and broadcasts its handle.
    if (rank == 0) {
      check_driver(cuMulticastCreate(&m.mc_handle, &mc_prop), "cuMulticastCreate(MNNVL)");
      int mc_fd = -1;
      check_driver(cuMemExportToShareableHandle(&mc_fd, m.mc_handle,
                                                CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0),
                   "cuMemExportToShareableHandle(MNNVL multicast)");
      try {
        for (std::int64_t peer = 1; peer < world_size; ++peer) exchange.send(peer, 2, mc_fd);
      } catch (...) {
        ::close(mc_fd);
        throw;
      }
      ::close(mc_fd);
    } else {
      const int fd = exchange.receive(0, 2);
      const CUresult status = cuMemImportFromShareableHandle(
          &m.mc_handle, reinterpret_cast<void*>(static_cast<std::intptr_t>(fd)),
          CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR);
      ::close(fd);
      check_driver(status, "cuMemImportFromShareableHandle(MNNVL multicast)");
    }
    CUdevice cu_device{};
    check_driver(cuDeviceGet(&cu_device, device), "cuDeviceGet(MNNVL)");
    check_driver(cuMulticastAddDevice(m.mc_handle, cu_device), "cuMulticastAddDevice(MNNVL)");
    check_driver(cuMemAddressReserve(&m.mc_ptr, size, mc_granularity, 0, 0),
                 "cuMemAddressReserve(MNNVL multicast)");
    check_driver(cuMemMap(m.mc_ptr, size, 0, m.mc_handle, 0), "cuMemMap(MNNVL multicast)");
    m.mc_mapped = true;
    check_driver(cuMemSetAccess(m.mc_ptr, size, &access, 1), "cuMemSetAccess(MNNVL multicast)");
    check_driver(cuMulticastBindMem(m.mc_handle, 0, m.uc_handles[self], 0, size, 0),
                 "cuMulticastBindMem(MNNVL)");
    m.mc_bound = true;

    // SymmDeviceMemory zeroes the local signal pad; McastGPUBuffer's usable
    // size excludes it; the workspace splits it into three Lamport buffers
    // and initializes them to float32 -0.0 (lamport_initialize(rank, fp32)).
    const CUdeviceptr local = m.uc_base + size * self;
    const auto signal_pad_offset = static_cast<std::size_t>(round_up_to(requested, 16));
    check_driver(cuMemsetD8(local + signal_pad_offset, 0, kMnnvlSignalPadSize),
                 "cuMemsetD8(MNNVL signal pad)");
    const std::size_t usable = size - kMnnvlSignalPadSize;
    m.buffer_size_bytes = static_cast<std::int64_t>(usable) / kMnnvlLamportBuffers /
                          kMnnvlBufferAlignment * kMnnvlBufferAlignment;
    check_driver(cuMemsetD32(local, 0x80000000u, usable / 4), "cuMemsetD32(MNNVL Lamport)");
    std::vector<std::int64_t> pointers;
    pointers.reserve(static_cast<std::size_t>(world_size));
    for (std::int64_t peer = 0; peer < world_size; ++peer)
      pointers.push_back(
          static_cast<std::int64_t>(m.uc_base + size * static_cast<std::size_t>(peer)));
    const auto on_device = at::TensorOptions().device(at::Device(at::kCUDA, device));
    m.uc_ptrs_dev = at::tensor(pointers, at::TensorOptions().dtype(at::kLong)).to(on_device);
    // [cur idx, dirty idx, bytes per buffer, dirty num stages,
    //  numBytesToClear[4], access count] (uint32 on the device).
    m.buffer_flags =
        at::tensor(std::vector<std::int32_t>{0, 2, static_cast<std::int32_t>(m.buffer_size_bytes),
                                             0, 0, 0, 0, 0, 0},
                   at::TensorOptions().dtype(at::kInt))
            .to(on_device);
    check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize(MNNVL setup)");
  } catch (const std::exception& failure) {
    error = failure.what();
  } catch (...) {
    error = "non-standard FlashInfer MNNVL setup failure";
  }
  rendezvous->commit_mapping(error.empty(), error);
  if (!error.empty()) throw std::runtime_error(error);
  check_cuda(cudaSetDevice(original_device), "cudaSetDevice(MNNVL restore)");
}

FlashinferMnnvlAllreduce::~FlashinferMnnvlAllreduce() = default;

bool FlashinferMnnvlAllreduce::can_run(const at::Tensor& input) const {
  const auto& m = *impl_;
  if (!input.is_cuda() || !input.is_contiguous() || input.dim() != 2 ||
      input.scalar_type() != at::kBFloat16 || input.device().index() != m.device ||
      input.size(0) <= 0 || input.size(0) > m.max_tokens || input.size(1) != m.hidden_size)
    return false;
  const bool oneshot = mnnvl_use_oneshot(m.world_size, input.size(0), m.hidden_size);
  return mnnvl_required_bytes(m.world_size, input.size(0), m.hidden_size, oneshot) <=
         m.buffer_size_bytes;
}

std::pair<at::Tensor, at::Tensor> FlashinferMnnvlAllreduce::residual_rmsnorm(
    const at::Tensor& input, const at::Tensor& residual, const at::Tensor& gamma, double eps) {
  auto& m = *impl_;
  if (!can_run(input) || !residual.is_contiguous() || residual.sizes() != input.sizes() ||
      residual.scalar_type() != at::kBFloat16 || residual.device() != input.device() ||
      !gamma.is_contiguous() || gamma.dim() != 1 || gamma.size(0) != m.hidden_size ||
      gamma.scalar_type() != at::kBFloat16 || gamma.device() != input.device())
    throw std::invalid_argument(
        "FlashInfer MNNVL all-reduce residual RMSNorm needs contiguous bf16 input and residual "
        "within the workspace and a bf16 [hidden] weight");
  auto norm_out = at::empty_like(input);
  auto residual_out = at::empty_like(residual);
  const bool oneshot = mnnvl_use_oneshot(m.world_size, input.size(0), m.hidden_size);
  DlView input_view(input);
  DlView flags_view(m.buffer_flags);
  DlView norm_view(norm_out);
  DlView residual_out_view(residual_out);
  DlView residual_in_view(residual);
  DlView gamma_view(gamma);
  TvmStreamScope stream(m.device);
  // trtllm_mnnvl_allreduce_fusion(input, multicast_ptr, buffer_ptrs_dev,
  // buffer_ptr_local, buffer_flags, nranks, rank, rmsnorm_fusion,
  // launch_with_pdl, use_oneshot, output, residual_out, residual_in, gamma,
  // epsilon, weight_bias, quant_type, quant_out, sf_out, output_scale,
  // layout_code), with launch_with_pdl=True and weight_bias=0.0.
  tvm::ffi::Function::InvokeExternC(
      nullptr, reinterpret_cast<TVMFFISafeCallType>(m.fusion), input_view.view(),
      static_cast<std::int64_t>(m.mc_ptr),
      reinterpret_cast<std::int64_t>(m.uc_ptrs_dev.data_ptr()),
      static_cast<std::int64_t>(m.uc_base + m.allocation_size * static_cast<std::size_t>(m.rank)),
      flags_view.view(), m.world_size, m.rank, true, true, oneshot, norm_view.view(),
      residual_out_view.view(), residual_in_view.view(), gamma_view.view(), eps, 0.0, nullptr,
      nullptr, nullptr, nullptr, nullptr);
  ++m.calls;
  return {std::move(norm_out), std::move(residual_out)};
}

std::uint64_t FlashinferMnnvlAllreduce::call_count() const { return impl_->calls; }

}  // namespace qvac_grid
