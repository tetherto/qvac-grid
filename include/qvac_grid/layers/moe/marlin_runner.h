#pragma once
#include "qvac_grid/utils/json.h"
#include "qvac_grid/layers/moe/moe_runner.h"
#include <cstdint>
#include <string_view>
#include <vector>

namespace qvac_grid {
struct MarlinMoeGemmCall {
  at::Tensor a;
  at::Tensor c;
  at::Tensor b_q_weight;
  at::Tensor b_bias;
  at::Tensor b_scales;
  at::Tensor global_scale;
  at::Tensor b_zeros;
  at::Tensor g_idx;
  at::Tensor perm;
  at::Tensor workspace;
  at::Tensor sorted_token_ids;
  at::Tensor expert_ids;
  at::Tensor num_tokens_post_padded;
  at::Tensor topk_weights;
  at::Tensor a_tmp;
  at::Tensor c_tmp;
  std::int64_t moe_block_size{};
  std::int64_t top_k{};
  bool mul_topk_weights{};
  std::int64_t size_m{};
  std::int64_t size_n{};
  std::int64_t size_k{};
  std::int64_t num_groups{};
  std::int64_t group_size{};
  bool use_atomic_add{};
  bool use_fp32_reduce{};
  // fused_marlin_moe's down GEMM: zero the rows of inactive prefix blocks.
  bool zero_inactive_output{};
};

// One entry of a package's optional `marlin_moe` data file: the Marlin
// block_size_m fused_marlin_moe uses for `min_tokens..max_tokens` (inclusive)
// routed tokens of one expert GEMM shape on one GPU, in place of the
// occupancy heuristic.
// `intermediate_size` is Marlin's per-rank N (w2.shape[1] * 16, padded).
struct MarlinBlockSizeRange {
  std::int64_t num_experts{};
  std::int64_t top_k{};
  std::int64_t hidden_size{};
  std::int64_t intermediate_size{};
  std::int64_t min_tokens{};
  std::int64_t max_tokens{};
  std::int64_t block_size_m{};
};

// The `block_size_m` entries of a `marlin_moe` table for `device_name`. A
// malformed table, a block size Marlin has no tile for, or two overlapping
// token ranges of one shape and device throw.
[[nodiscard]] std::vector<MarlinBlockSizeRange> marlin_moe_block_size_ranges(
    const json::Value& table, std::string_view device_name);

// fused_marlin_moe's block_size_m: the range covering `tokens` for this shape,
// otherwise the occupancy heuristic (the first of 8/16/32/48/64 with
// tokens * top_k / num_experts / block < 0.9, else 64).
[[nodiscard]] std::int64_t marlin_moe_block_size(
    std::int64_t tokens, std::int64_t top_k, std::int64_t num_experts,
    std::int64_t hidden_size, std::int64_t intermediate_size,
    const std::vector<MarlinBlockSizeRange>& ranges);

// Package adapters bind existing compiled kernels; the runner has no model
// dependency.
struct MarlinMoeKernels {
  int l2_cache_bytes{};
  // This device's entries of the package's `marlin_moe` table (empty without).
  std::vector<MarlinBlockSizeRange> block_size_ranges;
  std::function<at::Tensor(const at::Tensor &, int64_t, int64_t)> marlin_repack;
  std::function<void(const MarlinMoeGemmCall &)> marlin_moe_gemm;
  std::function<void(const at::Tensor &, int64_t, at::Tensor &, at::Tensor &,
                     at::Tensor &)>
      moe_align_single_token;
  std::function<void(const at::Tensor &, int64_t, int64_t, at::Tensor &,
                     at::Tensor &, at::Tensor &, at::Tensor &, bool, bool,
                     bool)>
      moe_align_block_size;
  // Gated SiLU of fused_marlin_moe: the rounded kernel with a clamp limit,
  // the fast-math silu_and_mul without one. Each is bound only when the
  // package carries its module.
  std::function<void(const at::Tensor &, at::Tensor &, double)>
      silu_and_mul_with_activation_rounding;
  std::function<void(const at::Tensor &, at::Tensor &)> silu_and_mul;
  std::function<at::Tensor(const at::Tensor &)> topk_sum;
  std::function<at::Tensor(const at::Tensor &, double)> moe_sum_reduce;
  std::function<void(const MoeRunnerConfig&)> prepare_packed_prefill;
  std::function<void(const at::Tensor& down, const at::Tensor& map, const at::Tensor& ids,
                     double scale, const at::Tensor& output)> packed_sum;
};
class PackageKernels;
MarlinMoeKernels make_marlin_moe_kernels(const PackageKernels& kernels);
struct MarlinMoeQuantInfo : MoeQuantInfo {
  at::Tensor w13_qweight, w2_qweight, w13_scales, w2_scales;
  at::Tensor w13_global_scale, w2_global_scale;
  // Resolved from the activation dtype/device, as fused_marlin_moe does.
  bool use_atomic_add = false;
};
struct MarlinMoeTrace {
  at::Tensor gate_up, activated, down, output;
  at::Tensor sorted_token_ids, expert_ids, num_tokens_post_padded;
};
MarlinMoeTrace fused_marlin_moe(const at::Tensor &hidden_states,
                                const StandardTopKOutput &routing,
                                const MarlinMoeQuantInfo &quant,
                                const MoeRunnerConfig &config,
                                const MarlinMoeKernels &ops, int64_t num_sms,
                                const MarlinMoeTrace *replay_alignment = nullptr);
void packed_marlin_moe_out(const at::Tensor&, const StandardTopKOutput&,
    const MarlinMoeQuantInfo&, const MoeRunnerConfig&, const MarlinMoeKernels&,
    std::int64_t num_sms, at::Tensor output);
std::unique_ptr<MoeRunner> make_marlin_moe_runner(const MoeRunnerConfig& config,
    const MarlinMoeKernels& ops, std::int64_t num_sms);
} // namespace qvac_grid
