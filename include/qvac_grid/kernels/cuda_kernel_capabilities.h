#pragma once
#include <cuda_runtime_api.h>
#include <stdexcept>
#include <string>
namespace qvac_grid {
// Whether `device` supports programmatic dependent launch (PDL): a hardware
// launch capability, independent of a model or a kernel specialization's
// architecture.
inline bool cuda_arch_supports_pdl(int device) {
  int major=0;
  auto status=cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,device);
  if(status!=cudaSuccess)throw std::runtime_error(std::string("query CUDA PDL capability: ")+cudaGetErrorString(status));
  return major>=9;
}
}
