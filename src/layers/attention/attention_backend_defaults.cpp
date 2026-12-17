#include "qvac_grid/layers/attention/attention_backend_defaults.h"
#include "qvac_grid/kernels/kernel_backend_defaults.h"

#include <cuda_runtime.h>

#include <stdexcept>

namespace qvac_grid {

AttentionBackendDefaultContext cuda_attention_backend_default_context(int device) {
  int major = 0;
  const auto status = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
  if (status != cudaSuccess)
    throw std::runtime_error(std::string("attention platform discovery: ") +
                             cudaGetErrorString(status));
  AttentionBackendDefaultContext result;
  // The CUDA version is the build's, not the installed driver's; native code
  // and LibTorch share the CUDA toolchain the build uses. These are platform
  // predicates, not kernel specializations.
  result.is_hopper_with_cuda_12_3 = major == 9 && CUDART_VERSION >= 12030;
  result.is_sm100 = CudaBackendDomain{major, 0, CUDART_VERSION}.is_sm100();
  // FlashInfer is a required runtime-compiler dependency of CUDA builds.
  // Missing recipes are rejected by the package loader, never a fallback.
  result.has_flashinfer = true;
  return result;
}

}  // namespace qvac_grid
