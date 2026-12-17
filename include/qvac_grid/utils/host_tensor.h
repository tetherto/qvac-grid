#pragma once

#include "qvac_grid/utils/confidential_compute.h"

#include <ATen/Functions.h>
#include <algorithm>
#include <vector>

namespace qvac_grid {

// CPU metadata (pinned when is_pin_memory_available) for a following
// to(non_blocking=True). LibTorch records the asynchronous copy on its pinned
// allocator, keeping the staging allocation alive until the consuming CUDA
// stream is done; pageable staging is copied at issue. Each call owns a
// snapshot; callers may immediately reuse their vectors.
template <typename T>
at::Tensor pinned_host_tensor(const std::vector<T> &values, at::ScalarType dtype,
                              const at::Device &device) {
  auto host = at::empty({static_cast<std::int64_t>(values.size())},
                        at::TensorOptions().device(at::kCPU).dtype(dtype)
                            .pinned_memory(is_pin_memory_available(device)));
  if (!values.empty())
    std::copy(values.begin(), values.end(), host.template data_ptr<T>());
  return host;
}

template <typename T>
at::Tensor host_tensor(const std::vector<T> &values, at::ScalarType dtype,
                       const at::Device &device) {
  return pinned_host_tensor(values, dtype, device)
      .to(device, /*non_blocking=*/device.is_cuda(), /*copy=*/true);
}

// The same snapshot copied straight into an existing (graph-static) buffer:
// one H2D copy, no intermediate device tensor. copy_ records the pinned
// block on the current stream like to() does.
template <typename T>
void copy_host_values(const at::Tensor &dst, const std::vector<T> &values,
                      at::ScalarType dtype) {
  dst.copy_(pinned_host_tensor(values, dtype, dst.device()),
            /*non_blocking=*/dst.is_cuda());
}

} // namespace qvac_grid
