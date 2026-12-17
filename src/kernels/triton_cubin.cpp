#include "qvac_grid/kernels/triton_cubin.h"

#include <cuda_runtime_api.h>

#include <stdexcept>
#include <string>
#include <utility>

namespace qvac_grid {
namespace {

void check_cuda(CUresult result, const char* operation) {
  if (result == CUDA_SUCCESS) {
    return;
  }
  const char* name = nullptr;
  const char* message = nullptr;
  cuGetErrorName(result, &name);
  cuGetErrorString(result, &message);
  throw std::runtime_error(
      std::string(operation) + ": " + (name ? name : "CUDA_ERROR") +
      ": " + (message ? message : "unknown CUDA driver error"));
}

void check_runtime(cudaError_t result, const char* operation) {
  if (result != cudaSuccess) {
    throw std::runtime_error(
        std::string(operation) + ": " + cudaGetErrorString(result));
  }
}

class DeviceScope final {
 public:
  explicit DeviceScope(int target) {
    check_runtime(cudaGetDevice(&previous_), "cudaGetDevice(cubin)");
    if (previous_ != target) {
      check_runtime(cudaSetDevice(target), "cudaSetDevice(cubin)");
      changed_ = true;
    }
  }
  ~DeviceScope() {
    if (changed_) cudaSetDevice(previous_);
  }

 private:
  int previous_{};
  bool changed_{false};
};

}  // namespace

TritonCubin::TritonCubin(
    std::string cubin_path,
    std::string kernel_name,
    std::uint32_t threads_per_block,
    std::uint32_t dynamic_shared_bytes,
    int device_index,
    bool launch_pdl,
    bool append_triton_scratch,
    std::uint32_t cluster_size)
    : threads_per_block_(threads_per_block),
      dynamic_shared_bytes_(dynamic_shared_bytes),
      launch_pdl_(launch_pdl),
      append_triton_scratch_(append_triton_scratch),
      cluster_size_(cluster_size) {
  if (threads_per_block_ == 0 || cluster_size_ == 0) {
    throw std::invalid_argument("invalid CUDA cubin launch dimensions");
  }
  check_cuda(cuInit(0), "cuInit");
  if (device_index < 0) {
    check_runtime(cudaGetDevice(&device_index_), "cudaGetDevice(cubin owner)");
  } else {
    device_index_ = device_index;
  }
  DeviceScope scope(device_index_);
  // CUDA Driver module loading requires a current context. LibTorch normally
  // creates the primary context before kernel activation, but the package
  // validator deliberately exercises binding before allocating tensors. This
  // is constructor-only: doing it from launch() would invalidate graph capture.
  check_runtime(cudaFree(nullptr), "cudaFree(cubin context initialization)");
  check_cuda(cuModuleLoad(&module_, cubin_path.c_str()), "cuModuleLoad");
  try {
    check_cuda(
        cuModuleGetFunction(&function_, module_, kernel_name.c_str()),
        "cuModuleGetFunction");
    if (dynamic_shared_bytes_ != 0) {
      check_cuda(
          cuFuncSetAttribute(
              function_,
              CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
              static_cast<int>(dynamic_shared_bytes_)),
          "cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)");
      reserved_shared_bytes_ = dynamic_shared_bytes_;
    }
  } catch (...) {
    cuModuleUnload(module_);
    module_ = nullptr;
    throw;
  }
}

void TritonCubin::configure_dynamic_shared_bytes(std::uint32_t bytes) {
  DeviceScope scope(device_index_);
  if (bytes != 0) {
    check_cuda(
        cuFuncSetAttribute(
            function_, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
            static_cast<int>(bytes)),
        "cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)");
  }
  dynamic_shared_bytes_ = bytes;
  reserved_shared_bytes_ = bytes;
}

void TritonCubin::reserve_dynamic_shared_bytes(std::uint32_t bytes) {
  if (bytes <= reserved_shared_bytes_) return;
  DeviceScope scope(device_index_);
  check_cuda(
      cuFuncSetAttribute(
          function_, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
          static_cast<int>(bytes)),
      "cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)");
  reserved_shared_bytes_ = bytes;
}

TritonCubin::~TritonCubin() {
  if (module_ != nullptr) {
    int previous = 0;
    cudaGetDevice(&previous);
    cudaSetDevice(device_index_);
    cuModuleUnload(module_);
    cudaSetDevice(previous);
  }
}

void TritonCubin::launch(
    std::uint32_t grid_x,
    std::uint32_t grid_y,
    std::uint32_t grid_z,
    std::vector<void*> arguments,
    CUstream stream) const {
  launch(grid_x, grid_y, grid_z, std::move(arguments), stream, dynamic_shared_bytes_);
}

void TritonCubin::launch(
    std::uint32_t grid_x,
    std::uint32_t grid_y,
    std::uint32_t grid_z,
    std::vector<void*> arguments,
    CUstream stream,
    std::uint32_t dynamic_shared_bytes) const {
  if (dynamic_shared_bytes > reserved_shared_bytes_ && dynamic_shared_bytes > 48 * 1024)
    throw std::runtime_error("cubin launch needs " + std::to_string(dynamic_shared_bytes) +
                             " bytes of dynamic shared memory, but only " +
                             std::to_string(reserved_shared_bytes_) + " were reserved");
  DeviceScope scope(device_index_);
  // Triton (3.7 and 3.8, triton/backends/nvidia/driver.c launch) appends two
  // ABI parameters to every generated kernel for global and profiling scratch
  // storage, even when both metadata sizes are zero. The compile sidecar
  // rejects kernels whose sizes are not zero (triton_kernels.check_native_launch).
  CUdeviceptr global_scratch = 0;
  CUdeviceptr profile_scratch = 0;
  if (append_triton_scratch_) {
    arguments.push_back(&global_scratch);
    arguments.push_back(&profile_scratch);
  }

  CUlaunchConfig config{};
  config.gridDimX = grid_x;
  config.gridDimY = grid_y;
  config.gridDimZ = grid_z;
  config.blockDimX = threads_per_block_;
  config.blockDimY = 1;
  config.blockDimZ = 1;
  config.sharedMemBytes = dynamic_shared_bytes;
  config.hStream = stream;
  CUlaunchAttribute attributes[2]{};
  unsigned attribute_count = 0;
  if (cluster_size_ > 1) {
    auto& cluster = attributes[attribute_count++];
    cluster.id = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
    cluster.value.clusterDim.x = cluster_size_;
    cluster.value.clusterDim.y = 1;
    cluster.value.clusterDim.z = 1;
  }
  if (launch_pdl_) {
    auto& pdl = attributes[attribute_count++];
    pdl.id = CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
    pdl.value.programmaticStreamSerializationAllowed = 1;
  }
  config.attrs = attribute_count == 0 ? nullptr : attributes;
  config.numAttrs = attribute_count;
  check_cuda(
      cuLaunchKernelEx(&config, function_, arguments.data(), nullptr),
      "cuLaunchKernelEx");
}

}  // namespace qvac_grid
