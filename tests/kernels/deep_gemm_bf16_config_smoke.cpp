#include "qvac_grid/kernels/deep_gemm_aot.h"

#include <cstdint>
#include <iostream>
#include <iterator>
#include <string>

// deep_gemm_sm90_bf16_config against the configurations sgl-deep-gemm
// prints with DG_PRINT_CONFIGS=1 for Qwen3.8-Flash-Next TP2 with
// --enable-deterministic-inference on an H100 SXM (132 SMs): one shape for
// each distinct configuration seen. Each row matches sgl-deep-gemm 0.1.7
// and 0.2.3.post2 (bf16_gemm_nn with deterministic algorithms, as the
// batch-invariant matmul calls it).
namespace {

struct Row {
  std::int64_t m, n, k, block_m, block_n, cluster_m, cluster_n, shared_bytes, stages;
};

constexpr Row kUpstream[] = {
    {1, 512, 2560, 16, 16, 1, 1, 66816, 16},
    {17, 512, 2560, 32, 16, 1, 1, 99584, 16},
    {33, 512, 2560, 64, 16, 1, 1, 166144, 16},
    {1436, 512, 2560, 64, 48, 1, 2, 221440, 15},
    {3000, 640, 2560, 128, 128, 1, 1, 229632, 6},
    {1, 2560, 320, 16, 32, 1, 1, 99584, 16},
    {17, 2560, 320, 32, 32, 1, 1, 133376, 16},
    {33, 2560, 320, 64, 32, 1, 1, 200960, 16},
    {100, 2560, 320, 64, 48, 1, 1, 221440, 15},
    {422, 2560, 320, 64, 144, 1, 1, 231680, 8},
    {620, 2560, 320, 128, 112, 1, 1, 213248, 6},
    {808, 2560, 2560, 128, 144, 1, 1, 211200, 5},
    {1000, 2560, 320, 128, 160, 1, 1, 225536, 5},
    {1, 6656, 2560, 16, 64, 1, 1, 166144, 16},
    {17, 6656, 2560, 32, 64, 1, 1, 200960, 16},
    {33, 6656, 2560, 64, 64, 1, 1, 221440, 13},
    {100, 6656, 2560, 64, 112, 1, 1, 217344, 9},
    {129, 6656, 2560, 64, 80, 2, 1, 231680, 12},
    {422, 6656, 2560, 128, 208, 1, 1, 225536, 4},
    {620, 6656, 2560, 128, 256, 1, 1, 213248, 3},
    {808, 6656, 2560, 128, 192, 2, 1, 213248, 4},
    {100, 8240, 2560, 64, 128, 1, 1, 213248, 8},
    {129, 8240, 2560, 64, 96, 2, 1, 217344, 10},
    {261, 8240, 2560, 128, 192, 1, 1, 213248, 4},
    {422, 8240, 2560, 256, 128, 1, 1, 213248, 3},
    {808, 8240, 2560, 128, 224, 2, 1, 192768, 3},
    {1000, 8240, 2560, 256, 128, 1, 2, 213248, 3},
    {1, 10240, 2560, 16, 80, 1, 1, 199936, 16},
    {17, 10240, 2560, 32, 80, 1, 1, 220416, 15},
    {33, 10240, 2560, 64, 80, 1, 1, 231680, 12},
    {100, 10240, 2560, 128, 80, 1, 1, 207104, 7},
    {129, 10240, 2560, 64, 128, 2, 1, 213248, 8},
    {261, 10240, 2560, 128, 240, 1, 1, 203008, 3},
    {422, 10240, 2560, 128, 160, 2, 1, 225536, 5},
    {620, 10240, 2560, 128, 208, 2, 1, 225536, 4},
    {1436, 10240, 2560, 128, 240, 2, 1, 203008, 3},
    {1606, 10240, 2560, 128, 256, 2, 1, 213248, 3},
    {1, 124160, 2560, 16, 240, 2, 1, 205056, 6},
};

}  // namespace

int main() {
  int failures = 0;
  for (const Row& row : kUpstream) {
    const auto config = qvac_grid::deep_gemm_sm90_bf16_config(row.m, row.n, row.k, 132);
    if (config.block_m != row.block_m || config.block_n != row.block_n ||
        config.block_k != 64 || config.cluster_m != row.cluster_m ||
        config.cluster_n != row.cluster_n || config.shared_bytes != row.shared_bytes ||
        config.stages != row.stages) {
      ++failures;
      std::cerr << "m=" << row.m << " n=" << row.n << " k=" << row.k << ": got block "
                << config.block_m << "x" << config.block_n << " cluster " << config.cluster_m
                << "x" << config.cluster_n << " smem " << config.shared_bytes << " stages "
                << config.stages << ", upstream " << row.block_m << "x" << row.block_n
                << " cluster " << row.cluster_m << "x" << row.cluster_n << " smem "
                << row.shared_bytes << " stages " << row.stages << "\n";
    }
  }
  if (failures != 0) return 1;
  std::cout << "deep_gemm_bf16_configs=" << std::size(kUpstream) << "\n";
  return 0;
}
