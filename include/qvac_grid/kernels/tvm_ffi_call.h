#pragma once

// One-line calls of TVM-FFI safe-call entrypoints with LibTorch arguments.
// at::Tensor arguments become non-owning DLTensor views that live for the call;
// everything else (integers, floats, booleans, nullopt) is passed through. The
// call runs on LibTorch's current CUDA stream of `device`, which is published
// to the TVM-FFI environment as the FlashInfer and SGL JIT modules expect.

#include "qvac_grid/kernels/tvm_ffi_bridge.h"
#include "qvac_grid/kernels/aot_library.h"

#include <memory>
#include <tuple>
#include <type_traits>
#include <utility>

namespace qvac_grid {

// Argument passed as an owning tvm::ffi::Tensor (DLPack shares the LibTorch
// storage), for entrypoints typed Tensor instead of TensorView.
struct OwnedTensor {
  at::Tensor tensor;
};

namespace tvm_call_detail {

template <typename T>
auto hold(const T& value) {
  if constexpr (std::is_same_v<std::decay_t<T>, at::Tensor>) {
    return std::make_unique<tvm_bridge::DlView>(value);
  } else if constexpr (std::is_same_v<std::decay_t<T>, OwnedTensor>) {
    return tvm_bridge::owning_tensor(value.tensor);
  } else {
    return value;
  }
}

template <typename T>
decltype(auto) pass(T& held) {
  if constexpr (std::is_same_v<std::decay_t<T>,
                               std::unique_ptr<tvm_bridge::DlView>>) {
    return held->view();
  } else {
    return held;
  }
}

}  // namespace tvm_call_detail

template <typename... Args>
tvm::ffi::Any tvm_ffi_call(TVMFFISafeCallType function, const at::Device& device,
                           const Args&... args) {
  tvm_bridge::StreamScope stream(device);
  AotCallScope call(reinterpret_cast<void*>(function));
  auto held = std::make_tuple(tvm_call_detail::hold(args)...);
  return std::apply(
      [&](auto&... values) {
        return tvm::ffi::Function::InvokeExternC(nullptr, function,
                                                 tvm_call_detail::pass(values)...);
      },
      held);
}

}  // namespace qvac_grid
