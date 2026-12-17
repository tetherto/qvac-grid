#pragma once

#include <ATen/ATen.h>

namespace qvac_grid {
// The caller orders the current copy stream after the producer and fences it
// before reading the returned host tensor.
// CPU tensors retain their storage; accelerator storage is recorded on the
// copy stream before the source reference can be released.
[[nodiscard]] at::Tensor async_d2h(const at::Tensor& tensor);
}  // namespace qvac_grid
