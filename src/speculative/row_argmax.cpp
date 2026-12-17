#include "qvac_grid/speculative/row_argmax.h"
#include "qvac_grid/sampling/argmax.h"
namespace qvac_grid {
at::Tensor speculative_row_argmax(const PackageKernels& kernels, const at::Tensor& x) {
  return sampling_argmax(kernels, x);
}
}
