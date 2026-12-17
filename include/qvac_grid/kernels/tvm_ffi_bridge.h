#pragma once

// Small LibTorch <-> TVM-FFI adapters shared by the FlashInfer AOT modules the
// runtime loads at serving time. No Python is involved: the modules are plain
// shared objects exporting TVM-FFI safe-call symbols.

#include <ATen/ATen.h>
#include <ATen/DLConvertor.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>
#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/function.h>

#include <stdexcept>
#include <string>
#include <vector>

namespace qvac_grid::tvm_bridge {

inline DLDataType dl_dtype(at::ScalarType type) {
  switch (type) {
    case at::kBFloat16:
      return {kDLBfloat, 16, 1};
    case at::kHalf:
      return {kDLFloat, 16, 1};
    case at::kFloat:
      return {kDLFloat, 32, 1};
    case at::kShort:
      return {kDLInt, 16, 1};
    case at::kInt:
      return {kDLInt, 32, 1};
    case at::kLong:
      return {kDLInt, 64, 1};
    case at::kByte:
      return {kDLUInt, 8, 1};
    case at::kUInt64:
      return {kDLUInt, 64, 1};
    case at::kChar:
      return {kDLInt, 8, 1};
    case at::kBool:
      return {kDLBool, 8, 1};
    case at::kFloat8_e8m0fnu:
      return {kDLFloat8_e8m0fnu, 8, 1};
    case at::kFloat8_e4m3fn:
      return {kDLFloat8_e4m3fn, 8, 1};
    default:
      throw std::invalid_argument("unsupported TVM-FFI dtype for LibTorch tensor");
  }
}

inline at::ScalarType torch_dtype(DLDataType type) {
  if (type.lanes != 1)
    throw std::invalid_argument("vector DLPack dtypes are unsupported");
  if (type.code == kDLUInt && type.bits == 8) return at::kByte;
  if (type.code == kDLUInt && type.bits == 64) return at::kUInt64;
  if (type.code == kDLInt && type.bits == 8) return at::kChar;
  if (type.code == kDLBool && type.bits == 8) return at::kBool;
  if (type.code == kDLInt && type.bits == 32) return at::kInt;
  if (type.code == kDLInt && type.bits == 64) return at::kLong;
  if (type.code == kDLFloat && type.bits == 16) return at::kHalf;
  if (type.code == kDLFloat && type.bits == 32) return at::kFloat;
  if (type.code == kDLBfloat && type.bits == 16) return at::kBFloat16;
  if (type.code == kDLFloat8_e4m3fn && type.bits == 8)
    return at::kFloat8_e4m3fn;
  if (type.code == kDLFloat8_e8m0fnu && type.bits == 8)
    return at::kFloat8_e8m0fnu;
  throw std::invalid_argument("unsupported DLPack dtype for LibTorch allocation");
}

struct TorchManagedTensor {
  DLManagedTensorVersioned managed{};
  at::Tensor tensor;
  std::vector<std::int64_t> shape;
  std::vector<std::int64_t> strides;
};

inline void delete_torch_managed_tensor(DLManagedTensorVersioned* self) {
  delete static_cast<TorchManagedTensor*>(self->manager_ctx);
}

inline int allocate_torch_managed_tensor(
    DLTensor* prototype, DLManagedTensorVersioned** out, void* error_context,
    void (*set_error)(void*, const char*, const char*)) noexcept {
  try {
    if (prototype == nullptr || out == nullptr || prototype->ndim < 0)
      throw std::invalid_argument("invalid DLPack allocation prototype");
    std::vector<std::int64_t> shape;
    shape.assign(prototype->shape, prototype->shape + prototype->ndim);
    at::Device device = prototype->device.device_type == kDLCUDA
        ? at::Device(at::kCUDA, prototype->device.device_id)
        : at::Device(at::kCPU);
    auto* holder = new TorchManagedTensor;
    try {
      holder->tensor = at::empty(
          shape, at::TensorOptions().device(device).dtype(
                     torch_dtype(prototype->dtype)));
      holder->shape.assign(
          holder->tensor.sizes().begin(), holder->tensor.sizes().end());
      holder->strides.assign(
          holder->tensor.strides().begin(), holder->tensor.strides().end());
      holder->managed.version = {DLPACK_MAJOR_VERSION, DLPACK_MINOR_VERSION};
      holder->managed.manager_ctx = holder;
      holder->managed.deleter = &delete_torch_managed_tensor;
      holder->managed.flags = 0;
      holder->managed.dl_tensor = {
          .data = holder->tensor.data_ptr(),
          .device = prototype->device,
          .ndim = static_cast<std::int32_t>(holder->shape.size()),
          .dtype = prototype->dtype,
          .shape = holder->shape.data(),
          .strides = holder->strides.data(),
          .byte_offset = 0,
      };
      *out = &holder->managed;
      return 0;
    } catch (...) {
      delete holder;
      throw;
    }
  } catch (const std::exception& error) {
    if (set_error) set_error(error_context, "RuntimeError", error.what());
    return -1;
  } catch (...) {
    if (set_error)
      set_error(error_context, "RuntimeError",
                "unknown LibTorch DLPack allocation failure");
    return -1;
  }
}

// Non-owning DLTensor view over a LibTorch tensor that stays alive for the
// duration of one call.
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
    tensor.dtype = dl_dtype(value.scalar_type());
    tensor.shape = shape.data();
    tensor.strides = strides.data();
    tensor.byte_offset = 0;
  }

  [[nodiscard]] tvm::ffi::TensorView view() const {
    return tvm::ffi::TensorView(&tensor);
  }
};

// Owning TVM-FFI tensor that keeps the LibTorch storage alive through DLPack.
inline tvm::ffi::Tensor owning_tensor(const at::Tensor& value) {
  return tvm::ffi::Tensor::FromDLPack(at::toDLPack(value));
}

// Publishes LibTorch's current CUDA stream to the TVM-FFI environment for the
// duration of one AOT call, as the FlashInfer modules read it from there.
class StreamScope final {
 public:
  explicit StreamScope(const at::Device& device) : device_(device.index()) {
    if (cudaGetDevice(&previous_device_) != cudaSuccess ||
        cudaSetDevice(device_) != cudaSuccess) {
      throw std::runtime_error("CUDA device selection failed for TVM-FFI call");
    }
    current_ = c10::cuda::getCurrentCUDAStream(device_).stream();
    if (TVMFFIEnvSetStream(kDLCUDA, device_, current_, &previous_) != 0) {
      cudaSetDevice(previous_device_);
      throw std::runtime_error("TVMFFIEnvSetStream failed for TVM-FFI call");
    }
    if (TVMFFIEnvSetDLPackManagedTensorAllocator(
            &allocate_torch_managed_tensor, 0, &previous_allocator_) != 0) {
      TVMFFIEnvSetStream(kDLCUDA, device_, previous_, nullptr);
      cudaSetDevice(previous_device_);
      throw std::runtime_error(
          "TVMFFIEnvSetDLPackManagedTensorAllocator failed");
    }
  }
  ~StreamScope() {
    TVMFFIEnvSetDLPackManagedTensorAllocator(
        previous_allocator_, 0, nullptr);
    TVMFFIEnvSetStream(kDLCUDA, device_, previous_, nullptr);
    cudaSetDevice(previous_device_);
  }
  StreamScope(const StreamScope&) = delete;
  StreamScope& operator=(const StreamScope&) = delete;

 private:
  std::int32_t device_;
  int previous_device_{};
  TVMFFIStreamHandle current_{nullptr};
  TVMFFIStreamHandle previous_{nullptr};
  DLPackManagedTensorAllocator previous_allocator_{nullptr};
};

}  // namespace qvac_grid::tvm_bridge
