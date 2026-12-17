#pragma once
#include "qvac_grid/kernels/package_kernels.h"

#include <stdexcept>
#include <string>

namespace qvac_grid {
// The package, rather than a model/GPU name, records the pinned Triton call
// ABI of each kernel whose launch arguments it determines (triton_call_abis).
// A package that does not declare the expected ABI is rejected.
inline void require_triton_call_abi(const PackageKernels& kernels,
    const char* operation, const char* expected) {
  for (const auto& file : kernels.manifest().data_files()) {
    if (file.name != "triton_call_abis") continue;
    const auto& abis = kernels.data(file.name).object();
    const auto it = abis.find(operation);
    if (it == abis.end()) break;
    if (it->second.string() != expected)
      throw std::runtime_error(std::string("unsupported Triton call ABI for ") + operation + ": " +
                               it->second.string() + " (requires " + expected + ")");
    return;
  }
  throw std::runtime_error(std::string("kernel package does not declare the ") + expected +
                           " Triton call ABI (triton_call_abis " + operation + ")");
}
}  // namespace qvac_grid
