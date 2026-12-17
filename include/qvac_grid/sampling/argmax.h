#pragma once
#include "qvac_grid/kernels/package_kernels.h"

namespace qvac_grid {
// sampling.argmax: select the package's CUDA implementation for aligned rows
// (NaNs never win), otherwise the ATen path.
at::Tensor sampling_argmax(const PackageKernels& kernels, const at::Tensor& logits);
bool has_sampling_argmax(const PackageKernels& kernels);
}  // namespace qvac_grid
