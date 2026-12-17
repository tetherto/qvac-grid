#pragma once

#include <ATen/ATen.h>
#include <tvm/ffi/c_api.h>

#include <map>
#include <memory>
#include <optional>
#include <string>

namespace qvac_grid {
class AutotuneTable;
class PackageKernels;

// UnquantizedLinearMethod's package GEMMs under --bf16-gemm-backend auto
// (outside SM10x): BF16 y = x W^T run by the package module that the stamped
// tuning table's "bf16_gemm_modules" section names for the exact (M, N, K).
// tools/aot/tune_identical_tactics.py records a module only where its output
// is bit-identical to F.linear's (the cuBLAS heuristic kernel) on that GPU and
// cuBLAS release, and faster, so outputs equal F.linear's. Shapes
// without an entry, a bias, strided rows or misaligned pointers return
// nullopt and the caller runs F.linear.
class PackageBf16Gemm final {
 public:
  // Null when the table records no module, the backend is not "auto", the
  // dtype is not BF16 or deterministic inference is on. Loads every recorded
  // module (before any CUDA graph capture) and throws when the package lacks
  // one.
  static std::shared_ptr<PackageBf16Gemm> create(const PackageKernels* kernels,
                                                 const AutotuneTable* tuning,
                                                 const at::Device& device, at::ScalarType dtype);
  [[nodiscard]] std::optional<at::Tensor> apply(const at::Tensor& x, const at::Tensor& weight,
                                                const std::optional<at::Tensor>& bias) const;

  // Runs `module`'s entry point "run" for x [M, K] and weight [N, K] into
  // out [M, N] (all BF16, contiguous rows). Exposed for the bit-identity test.
  void run(const std::string& module, const at::Tensor& x, const at::Tensor& weight,
           at::Tensor& out) const;

 private:
  PackageBf16Gemm(const AutotuneTable& tuning, std::map<std::string, TVMFFISafeCallType> functions);
  const AutotuneTable& tuning_;
  std::map<std::string, TVMFFISafeCallType> functions_;  // module id -> "run"
};
}  // namespace qvac_grid
