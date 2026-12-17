#pragma once
#include "qvac_grid/kernels/package_kernels.h"
namespace qvac_grid {
// Greedy speculative predictions use the sampling argmax (sampling_argmax).
at::Tensor speculative_row_argmax(const PackageKernels& kernels, const at::Tensor& logits);
}
