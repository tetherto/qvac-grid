// The token-major wo_a absorb must return the same BF16 words as the einsum
// it replaces, followed by the flatten that copied its [T, G, R] permutation.
#include "qvac_grid/models/deepseek_v41/deepseek_v41_attention.h"

#include <ATen/ATen.h>
#include <cuda_runtime_api.h>
#include <iostream>

int main() {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 77;
  try {
    at::manual_seed(20261201);
    const auto options = at::TensorOptions().device(at::kCUDA).dtype(at::kBFloat16);
    int failures = 0;
    // V4.1: 64 heads of width 512, o_groups 8 and o_lora_rank 1024 per
    // attention-TP rank count: TP1 (attention DP), TP2, TP4 and TP8.
    for (const std::int64_t tp : {1, 2, 4, 8}) {
      const std::int64_t heads = 64 / tp, groups = 8 / tp, rank = 1024, dim = 512;
      const auto wo_a = (at::randn({groups * rank, heads * dim / groups}, options) * 0.02).contiguous();
      for (const std::int64_t tokens : {0, 1, 7, 48, 128, 640, 2048, 4096}) {
      for (const bool padded : {false, true}) {
        // Sparse attention may return the real heads of a padded-head buffer.
        const auto output = padded ? at::randn({tokens, 2 * heads, dim}, options).narrow(1, 0, heads)
                                   : at::randn({tokens, heads, dim}, options);
        const auto width = heads * dim / groups;
        const auto expected = at::einsum("tgd,grd->tgr",
            {output.reshape({tokens, groups, width}), wo_a.view({groups, rank, width})}).flatten(1);
        const auto actual = qvac_grid::deepseek_v41_wo_a_token_major(output, wo_a, groups, rank).flatten(1);
        const auto changed = expected.view(at::kShort).ne(actual.view(at::kShort)).sum().item<std::int64_t>();
        if (!actual.is_contiguous() || actual.sizes() != expected.sizes() || changed) {
          std::cerr << "tp" << tp << " tokens " << tokens << (padded ? " padded" : "") << ": " << changed << "/" << expected.numel()
                    << " differing words" << (actual.is_contiguous() ? "" : ", not contiguous") << '\n';
          ++failures;
        }
      }
      }
    }
    if (!failures) std::cout << "token-major wo_a matched the einsum at every shape\n";
    return failures != 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
