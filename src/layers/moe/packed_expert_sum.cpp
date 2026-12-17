#include "qvac_grid/layers/moe/packed_expert_sum.h"
#include "qvac_grid/kernels/package_kernels.h"
#include <ATen/cuda/CUDAContext.h>
#include <algorithm>

namespace qvac_grid {
namespace {
constexpr char kernel[] = "post_reorder_deepgemm_triton_kernel";
constexpr char options[] = "{'debug': False, 'instrumentation_mode': ''}";
TritonLaunchArgs unpermute_args(const at::Tensor& down, const at::Tensor& output, const at::Tensor& map,
                                const at::Tensor& ids, const at::Tensor& weights, std::int64_t top_k,
                                std::int64_t tokens, std::int64_t hidden, std::int64_t block, float scale) {
  TritonLaunchArgs a;
  a.pointer(down).pointer(down).pointer(output).pointer(map).pointer(ids).pointer(weights)
      .integer(top_k).integer(tokens).integer(hidden).float32(scale)
      .constexpr_bool(false).constexpr_int(block).constexpr_int(3);
  return a;
}

} // namespace

void prepare_packed_expert_sum(const PackageKernels& kernels, std::int64_t hidden,
                               std::int64_t top_k, std::int64_t max_tokens) {
  auto x = triton_key_tensor(at::kBFloat16, {1, hidden});
  auto id = triton_key_tensor(at::kInt, {1, top_k});
  auto w = triton_key_tensor(at::kFloat, {1, top_k});
  for (auto tokens : triton_integer_class_values(max_tokens))
    for (std::int64_t block : {512, 1024})
      kernels.prepare_triton(kernel, unpermute_args(x, x, id, id, w, top_k, tokens, hidden, block, 1.0f).key(options));
}

void sum_packed_expert_rows(const PackageKernels& kernels, const at::Tensor& down, const at::Tensor& map,
    const at::Tensor& ids, const at::Tensor& weights, float scale, const at::Tensor& output) {
  const auto tokens = output.size(0), hidden = output.size(1);
  const auto* props = at::cuda::getDeviceProperties(output.get_device());
  const auto blocks = props->multiProcessorCount * props->maxThreadsPerMultiProcessor / 1024;
  const auto block = tokens * ((hidden + 511) / 512) <= blocks ? 512 : 1024;
  const auto nx = (hidden + block - 1) / block;
  const auto ny = std::clamp<std::int64_t>(blocks * 8 / nx, 1, tokens);
  auto args = unpermute_args(down, output, map, ids, weights, ids.size(1), tokens, hidden, block, scale);
  kernels.launch_triton(kernel, args, options, {static_cast<unsigned>(ny), static_cast<unsigned>(nx), 1},
      reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream(output.get_device()).stream()));
}
} // namespace qvac_grid
