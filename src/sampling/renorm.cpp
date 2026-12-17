#include "qvac_grid/sampling/renorm.h"
#include "qvac_grid/kernels/tvm_ffi_call.h"
namespace qvac_grid {
at::Tensor sampling_top_k_renorm(const PackageKernels& kernels, const at::Tensor& probs,
                               const at::Tensor& ks, bool deterministic) {
  auto out = at::empty_like(probs);
  auto states = at::zeros({1024 * 1024}, probs.options().dtype(at::kByte));
  tvm_ffi_call(kernels.tvm_function("sampling", "top_k_renorm_probs"), probs.device(),
               probs, out, OwnedTensor{ks}, std::int64_t{0}, deterministic, states);
  return out;
}
at::Tensor sampling_top_p_renorm(const PackageKernels& kernels, const at::Tensor& probs,
                               const at::Tensor& ps, bool deterministic) {
  const auto align256 = [](std::int64_t x) { return (x + 255) / 256 * 256; };
  const auto rows = probs.size(0), vocab = probs.size(1);
  const auto buf = std::max<std::int64_t>(align256(vocab / 32), 256);
  // AIR Top-P uses uint64 histograms in deterministic mode.
  const auto hist_bytes = deterministic ? 8 : 4;
  const auto size = align256(384 * rows) + align256(hist_bytes * 2048 * rows) +
                    align256(4 * 2048 * rows) + 2 * align256(4 * buf * rows);
  auto workspace = at::empty({size}, probs.options().dtype(at::kByte));
  auto out = at::empty_like(probs);
  tvm_ffi_call(kernels.tvm_function("sampling", "top_p_renorm_probs"), probs.device(),
               probs, out, OwnedTensor{ps}, 0.0, deterministic, workspace);
  return out;
}
}  // namespace qvac_grid
