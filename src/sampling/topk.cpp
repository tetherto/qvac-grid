#include "qvac_grid/sampling/topk.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/kernels/tvm_ffi_call.h"
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

namespace qvac_grid {
std::pair<at::Tensor, at::Tensor> RadixTopK::operator()(const at::Tensor& scores, std::int64_t k) {
  if (!scores.is_cuda()) {
    auto [values, ids] = at::topk(scores, k, -1);
    return {values, ids};
  }
  if (scores.get_device() != kernels_.device_index())
    throw std::invalid_argument("radix_topk requires the kernel package's device");
  const c10::cuda::CUDAGuard guard(scores.device());
  auto input = scores.contiguous();
  auto stream = c10::cuda::getCurrentCUDAStream(scores.get_device()).stream();
  cudaStreamCaptureStatus status;
  C10_CUDA_CHECK(cudaStreamIsCapturing(stream, &status));
  // The radix top-k row-state scratch. Histograms and counters are zeroed by
  // the last CTA before returning on the eager stream.
  constexpr std::int64_t scratch_bytes = 1024 * 1024;
  at::Tensor scratch;
  if (status != cudaStreamCaptureStatusNone) {
    scratch = at::zeros({scratch_bytes}, scores.options().dtype(at::kByte));
  } else {
    auto& cached = row_states_[reinterpret_cast<std::uintptr_t>(stream)];
    if (!cached.defined()) cached = at::zeros({scratch_bytes}, scores.options().dtype(at::kByte));
    scratch = cached;
  }
  auto values = at::empty({scores.size(0), k}, scores.options());
  auto ids32 = at::empty({scores.size(0), k}, scores.options().dtype(at::kInt));
  // Deterministic sorted calls are ineligible for both CUB and cluster top-k
  // on every architecture; this is the wrapper's radix branch, not a fallback.
  const bool sorted_cuda = k <= 2048;
  tvm_ffi_call(kernels_.tvm_function("topk", "radix_topk"), scores.device(),
      input, ids32, values, scratch, k, sorted_cuda, true, std::int64_t{0}, false);
  auto ids = ids32.to(at::kLong);
  if (sorted_cuda) return {values, ids};
  auto [sorted, order] = at::sort(values, true, -1, true);
  return {sorted, ids.gather(-1, order)};
}
}  // namespace qvac_grid
