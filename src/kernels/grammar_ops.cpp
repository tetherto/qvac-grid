#include "qvac_grid/kernels/grammar_ops.h"
#include "qvac_grid/kernels/package_kernels.h"

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace qvac_grid {

at::Tensor allocate_token_bitmask(std::int64_t vocab_size, std::int64_t batch_size,
                                 const at::Device& device) {
  if (vocab_size <= 0 || batch_size <= 0)
    throw std::invalid_argument("grammar mask needs a positive vocabulary and batch size");
  return at::full({batch_size, (vocab_size + 31) / 32}, -1,
                  at::TensorOptions().device(at::kCPU).dtype(at::kInt)
                      .pinned_memory(device.is_cuda()));
}

void apply_token_bitmask_inplace(at::Tensor& logits, const at::Tensor& bitmask,
                                const PackageKernels& kernels) {
  if (!logits.is_cuda() || !bitmask.is_cuda() ||
      logits.get_device() != kernels.device_index() || bitmask.device() != logits.device() ||
      (logits.scalar_type() != at::kFloat && logits.scalar_type() != at::kHalf &&
       logits.scalar_type() != at::kBFloat16) || bitmask.scalar_type() != at::kInt ||
      logits.dim() != 2 || bitmask.dim() != 2 ||
      !logits.is_contiguous() || !bitmask.is_contiguous() ||
      logits.size(0) != bitmask.size(0) || bitmask.size(1) <= 0 ||
      bitmask.size(1) > (logits.size(1) + 31) / 32 ||
      logits.size(0) <= 0 || logits.size(1) <= 0 ||
      logits.size(0) > std::numeric_limits<std::int32_t>::max() ||
      logits.size(1) > std::numeric_limits<std::int32_t>::max())
    throw std::invalid_argument("invalid grammar bitmask inputs");
  const c10::cuda::CUDAGuard guard(logits.device());
  int sm_count = 0;
  if (cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount,
                            kernels.device_index()) != cudaSuccess || sm_count <= 0)
    throw std::runtime_error("cannot query the device's SM count for grammar masking");
  constexpr std::int64_t block = 4096;
  const auto warps = block / 32 / (16 / logits.element_size());
  TritonLaunchArgs args;
  args.pointer(logits).pointer(bitmask).none().integer(logits.size(0))
      .integer(std::min<std::int64_t>(logits.size(1), bitmask.size(1) * 32))
      .integer(logits.size(1)).integer(bitmask.size(1)).constexpr_int(sm_count)
      .constexpr_int(block);
  kernels.launch_triton("apply_token_bitmask_inplace_kernel", args,
      "{'num_warps': " + std::to_string(warps) +
          ", 'num_stages': 3, 'debug': False, 'instrumentation_mode': ''}",
      {static_cast<std::uint32_t>(sm_count), 1, 1},
      c10::cuda::getCurrentCUDAStream(logits.get_device()).stream());
}

}  // namespace qvac_grid
