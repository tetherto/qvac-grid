#pragma once
#include "qvac_grid/layers/moe/moe_runner.h"
#include "qvac_grid/kernels/package_kernels.h"

#include <ATen/ATen.h>

namespace qvac_grid {
// FlashInfer TRT-LLM-Gen MoE helpers shared by its quantization methods.

// The TRT-LLM MoE row shuffle for epilogue_tile_m = 128: within each 32-row
// block, row r moves to (r % 4) * 8 + r / 4. For gated FC1 the rows are first
// reordered to interleave the two halves. result[new] = old.
at::Tensor trtllm_shuffle_row_indices(std::int64_t rows, bool gated, const at::Device&);

// Per expert, the byte view's rows take the permutation above, then each row
// splits into 128-byte blocks, blocks outermost. Rewrites `weight`
// ([E, M, K] BF16) in place and returns its [E, 2K/128, M, 64] view.
at::Tensor trtllm_bf16_block_layout(at::Tensor weight, bool gated);

// Bind legacy dynamic or specialized finalize exports before capture.
class TrtllmMoEFinalize {
 public:
  TrtllmMoEFinalize(const PackageKernels&, int64_t top_k, std::string_view method);
  at::Tensor forward(const DeferredFinalizeOutput&, const at::Tensor& shared_output) const;
 private:
  int64_t top_k_;
  TVMFFISafeCallType legacy_ = nullptr;
  std::map<std::string, TVMFFISafeCallType, std::less<>> functions_;
};
}  // namespace qvac_grid
