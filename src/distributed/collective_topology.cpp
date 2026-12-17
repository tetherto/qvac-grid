#include "qvac_grid/distributed/collective_topology.h"

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <nvml.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace qvac_grid {
namespace {

void check_cuda(cudaError_t status, const char* operation) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

std::string driver_error_name(CUresult status) {
  const char* name = nullptr;
  if (cuGetErrorName(status, &name) != CUDA_SUCCESS || name == nullptr)
    return "CUresult " + std::to_string(static_cast<int>(status));
  return name;
}

std::uint64_t ceil_align(std::uint64_t value, std::uint64_t align) {
  return (value + align - 1) / align * align;
}

// Restores the calling thread's CUDA device on scope exit.
class DeviceScope final {
 public:
  DeviceScope() { check_cuda(cudaGetDevice(&previous_), "cudaGetDevice"); }
  ~DeviceScope() { cudaSetDevice(previous_); }
  DeviceScope(const DeviceScope&) = delete;
  DeviceScope& operator=(const DeviceScope&) = delete;

  void select(int device) {
    check_cuda(cudaSetDevice(device), "cudaSetDevice");
    // The driver-API probes below need the device's primary context.
    check_cuda(cudaFree(nullptr), "cudaFree(context)");
  }

 private:
  int previous_ = 0;
};

// libnvidia-ml loads at run time. Each query runs in its own
// nvmlInit/nvmlShutdown pair.
class Nvml final {
 public:
  Nvml() {
    library_ = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
    if (library_ == nullptr) return;
    init_ = load<decltype(&nvmlInit_v2)>("nvmlInit_v2");
    shutdown_ = load<decltype(&nvmlShutdown)>("nvmlShutdown");
    by_pci_bus_id = load<decltype(&nvmlDeviceGetHandleByPciBusId_v2)>(
        "nvmlDeviceGetHandleByPciBusId_v2");
    p2p_status = load<decltype(&nvmlDeviceGetP2PStatus)>("nvmlDeviceGetP2PStatus");
    fabric_info = load<decltype(&nvmlDeviceGetGpuFabricInfoV)>("nvmlDeviceGetGpuFabricInfoV");
    initialized_ = init_ && shutdown_ && by_pci_bus_id && p2p_status && fabric_info &&
                   init_() == NVML_SUCCESS;
  }
  ~Nvml() {
    if (initialized_) shutdown_();
    if (library_ != nullptr) dlclose(library_);
  }
  Nvml(const Nvml&) = delete;
  Nvml& operator=(const Nvml&) = delete;

  [[nodiscard]] bool ok() const noexcept { return initialized_; }

  // The NVML handle of a CUDA device, matched by PCI bus ID.
  [[nodiscard]] bool handle(int device, nvmlDevice_t* out) const {
    char bus_id[32] = {};
    check_cuda(cudaDeviceGetPCIBusId(bus_id, sizeof(bus_id), device), "cudaDeviceGetPCIBusId");
    return by_pci_bus_id(bus_id, out) == NVML_SUCCESS;
  }

  decltype(&nvmlDeviceGetHandleByPciBusId_v2) by_pci_bus_id = nullptr;
  decltype(&nvmlDeviceGetP2PStatus) p2p_status = nullptr;
  decltype(&nvmlDeviceGetGpuFabricInfoV) fabric_info = nullptr;

 private:
  template <typename Function>
  Function load(const char* name) {
    return reinterpret_cast<Function>(dlsym(library_, name));
  }

  void* library_ = nullptr;
  decltype(&nvmlInit_v2) init_ = nullptr;
  decltype(&nvmlShutdown) shutdown_ = nullptr;
  bool initialized_ = false;
};

CUdevice driver_device(int device) {
  CUdevice handle{};
  const CUresult status = cuDeviceGet(&handle, device);
  if (status != CUDA_SUCCESS)
    throw std::runtime_error("cuDeviceGet: " + driver_error_name(status));
  return handle;
}

CUmemAllocationProp flashinfer_workspace_allocation_prop(int device) {
  CUmemAllocationProp prop{};
  prop.requestedHandleTypes = is_mnnvl_fabric_supported(device)
                                  ? CU_MEM_HANDLE_TYPE_FABRIC
                                  : CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = device;
  prop.allocFlags.gpuDirectRDMACapable = 1;
  return prop;
}

}  // namespace

bool cuda_peer_access_available(const std::vector<int>& devices) {
  for (int device : devices)
    for (int peer : devices) {
      if (device == peer) continue;
      int accessible = 0;
      check_cuda(cudaDeviceCanAccessPeer(&accessible, device, peer), "cudaDeviceCanAccessPeer");
      if (accessible == 0) return false;
    }
  return true;
}

void enable_cuda_peer_access(const std::vector<int>& devices) {
  DeviceScope scope;
  for (int device : devices) {
    scope.select(device);
    for (int peer : devices) {
      if (peer == device) continue;
      int accessible = 0;
      check_cuda(cudaDeviceCanAccessPeer(&accessible, device, peer), "cudaDeviceCanAccessPeer");
      if (accessible == 0)
        throw std::runtime_error("CUDA peer access is unavailable between devices " +
                                 std::to_string(device) + " and " + std::to_string(peer));
      const cudaError_t status = cudaDeviceEnablePeerAccess(peer, 0);
      if (status == cudaErrorPeerAccessAlreadyEnabled)
        cudaGetLastError();
      else
        check_cuda(status, "cudaDeviceEnablePeerAccess");
    }
  }
}

bool is_full_nvlink(const std::vector<int>& devices) {
  Nvml nvml;
  if (!nvml.ok()) return false;
  for (std::size_t i = 0; i < devices.size(); ++i)
    for (std::size_t j = i + 1; j < devices.size(); ++j) {
      nvmlDevice_t first{}, second{};
      if (!nvml.handle(devices[i], &first) || !nvml.handle(devices[j], &second)) return false;
      nvmlGpuP2PStatus_t status{};
      if (nvml.p2p_status(first, second, NVML_P2P_CAPS_INDEX_NVLINK, &status) != NVML_SUCCESS ||
          status != NVML_P2P_STATUS_OK)
        return false;
    }
  return true;
}

bool is_mnnvl_fabric_supported(int device) {
  int fabric_handle_supported = 0;
  const CUresult status = cuDeviceGetAttribute(
      &fabric_handle_supported, CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED,
      driver_device(device));
  if (status != CUDA_SUCCESS)
    throw std::runtime_error("cuDeviceGetAttribute(HANDLE_TYPE_FABRIC_SUPPORTED): " +
                             driver_error_name(status));
  if (fabric_handle_supported == 0) return false;
  // pynvml raises on any NVML failure here.
  Nvml nvml;
  nvmlDevice_t handle{};
  if (!nvml.ok() || !nvml.handle(device, &handle))
    throw std::runtime_error("NVML is unavailable for the fabric query of device " +
                             std::to_string(device));
  nvmlGpuFabricInfo_v2_t info{};
  info.version = nvmlGpuFabricInfo_v2;
  if (nvml.fabric_info(handle, reinterpret_cast<nvmlGpuFabricInfoV_t*>(&info)) != NVML_SUCCESS)
    throw std::runtime_error("nvmlDeviceGetGpuFabricInfoV failed for device " +
                             std::to_string(device));
  return info.state >= NVML_GPU_FABRIC_STATE_COMPLETED && info.clusterUuid[0] != 0;
}

bool cuda_multicast_available(const std::vector<int>& devices) {
  DeviceScope scope;
  scope.select(devices.front());
  for (int device : devices) {
    int supported = 0;
    if (cuDeviceGetAttribute(&supported, CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED,
                             driver_device(device)) != CUDA_SUCCESS ||
        supported == 0)
      return false;
  }
  CUmulticastObjectProp prop{};
  prop.numDevices = static_cast<unsigned int>(devices.size());
  prop.handleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
  std::size_t granularity = 0;
  prop.size = 1;
  if (cuMulticastGetGranularity(&granularity, &prop, CU_MULTICAST_GRANULARITY_MINIMUM) !=
      CUDA_SUCCESS)
    return false;
  prop.size = granularity;
  CUmemGenericAllocationHandle multicast{};
  if (cuMulticastCreate(&multicast, &prop) != CUDA_SUCCESS) return false;
  bool added = true;
  for (int device : devices)
    added = added && cuMulticastAddDevice(multicast, driver_device(device)) == CUDA_SUCCESS;
  cuMemRelease(multicast);
  return added;
}

std::array<std::uint64_t, 3> flashinfer_trtllm_workspace_buffer_sizes(
    std::int64_t world_size, std::int64_t max_token_num, std::int64_t hidden_dim,
    std::int64_t element_size) {
  const auto world = static_cast<std::uint64_t>(world_size);
  const auto elements = world * static_cast<std::uint64_t>(max_token_num) *
                        static_cast<std::uint64_t>(hidden_dim);
  const std::uint64_t buffer_size = elements * 2;
  const std::uint64_t flag_size = world * 256 * 4;
  const std::uint64_t max_comm_size = 2147483647ull & ~((1ull << 21) - 1);
  const std::uint64_t lamport_comm_size =
      std::min(elements * static_cast<std::uint64_t>(element_size), max_comm_size);
  const std::uint64_t lamport_buffer_size = lamport_comm_size * 3;
  // Each logical buffer is rounded to 2 MiB before the symmetric-memory
  // allocation.
  return {ceil_align(buffer_size, 1ull << 21), ceil_align(flag_size, 1ull << 21),
          ceil_align(lamport_buffer_size, 1ull << 21)};
}

FlashinferWorkspacePreflight flashinfer_workspace_preflight(const std::vector<int>& devices,
                                                            std::int64_t max_token_num,
                                                            std::int64_t hidden_dim,
                                                            std::int64_t element_size) {
  FlashinferWorkspacePreflight result;
  const auto buffers = flashinfer_trtllm_workspace_buffer_sizes(
      static_cast<std::int64_t>(devices.size()), max_token_num, hidden_dim, element_size);
  constexpr std::uint64_t kSignalPadSize = 2048;
  DeviceScope scope;
  // Every rank probes its own device; the BAND vote proceeds only if all pass.
  // Any exception during a probe counts as a failed probe.
  for (int device : devices) try {
    scope.select(device);
    const CUmemAllocationProp prop = flashinfer_workspace_allocation_prop(device);
    std::array<std::uint64_t, 3> allocation_sizes{};
    for (std::size_t index = 0; index < buffers.size(); ++index) {
      std::size_t granularity = 0;
      CUresult status = cuMemGetAllocationGranularity(&granularity, &prop,
                                                      CU_MEM_ALLOC_GRANULARITY_RECOMMENDED);
      if (status != CUDA_SUCCESS) {
        result.reason = "cuMemGetAllocationGranularity failed for FlashInfer workspace "
                        "preflight: " + driver_error_name(status);
        return result;
      }
      std::uint64_t allocation = ceil_align(buffers[index] + kSignalPadSize, granularity);
      CUmulticastObjectProp multicast{};
      multicast.numDevices = static_cast<unsigned int>(devices.size());
      multicast.size = allocation;
      multicast.handleTypes = prop.requestedHandleTypes;
      std::size_t multicast_granularity = 0;
      status = cuMulticastGetGranularity(&multicast_granularity, &multicast,
                                         CU_MULTICAST_GRANULARITY_RECOMMENDED);
      if (status != CUDA_SUCCESS) {
        result.reason = "cuMulticastGetGranularity failed for FlashInfer workspace "
                        "preflight: " + driver_error_name(status);
        return result;
      }
      allocation_sizes[index] = ceil_align(allocation, multicast_granularity);
    }
    // Probe the cuMemCreate sequence: create the allocations in order, then
    // release them.
    std::vector<CUmemGenericAllocationHandle> handles;
    bool created = true;
    for (const std::uint64_t size : allocation_sizes) {
      CUmemGenericAllocationHandle handle{};
      if (cuMemCreate(&handle, size, &prop, 0) != CUDA_SUCCESS) {
        created = false;
        break;
      }
      handles.push_back(handle);
    }
    for (auto it = handles.rbegin(); it != handles.rend(); ++it) cuMemRelease(*it);
    if (!created) {
      result.reason = "cuMemCreate probe failed on device " + std::to_string(device);
      return result;
    }
    for (const std::uint64_t size : allocation_sizes) result.probe_bytes += size;
  } catch (const std::exception& error) {
    result.reason = error.what();
    return result;
  }
  result.proceed = true;
  return result;
}

}  // namespace qvac_grid
