#include "qvac_grid/layers/moe/marlin_runner.h"

#include <iostream>

using namespace qvac_grid;

namespace {
void check(const at::Tensor& ids) {
  constexpr int64_t hidden = 32;
  const auto tokens = ids.size(0);
  const auto top_k = ids.size(1);
  auto x = at::arange(tokens * hidden, at::kFloat).reshape({tokens, hidden}).to(at::kBFloat16);
  auto weights = (at::arange(ids.numel(), at::kFloat) + 1).view_as(ids) / 17;
  auto owned = ids.ge(0);
  const auto local_count = owned.sum().item<int64_t>();
  MoeRunnerConfig config;
  config.num_experts = 8;
  config.num_local_experts = 4;
  config.top_k = top_k;
  config.hidden_size = hidden;
  config.swiglu_limit = 10.0;
  config.routed_scaling_factor = 1.375;
  MarlinMoeQuantInfo quant;
  quant.w2_qweight = at::empty({4, 1, hidden}, at::kInt);
  quant.w2_scales = quant.w13_scales = at::ones({4, 1});
  quant.w13_global_scale = at::ones({4});
  MarlinMoeKernels ops;
  at::Tensor local_ids;
  ops.moe_align_single_token = [&](const auto& routes, auto, auto&, auto&, auto&) { local_ids = routes; };
  ops.moe_align_block_size = [&](const auto& routes, auto, auto, auto&, auto&, auto&, auto&,
                                 bool, bool, bool) { local_ids = routes; };
  int projections = 0;
  ops.marlin_moe_gemm = [&](const MarlinMoeGemmCall& call) {
    TORCH_CHECK(call.size_m == local_count && call.c.size(0) == local_count && call.top_k == 1);
    if (call.mul_topk_weights) {
      auto value = call.a.repeat({1, 2}).to(at::kFloat) * (local_ids + 1) * call.topk_weights;
      call.c.copy_(value);
    } else {
      call.c.copy_(call.a);
    }
    ++projections;
  };
  ops.silu_and_mul_with_activation_rounding = [&](const auto& input, auto& out, double) {
    TORCH_CHECK(input.size(0) == local_count && out.size(0) == local_count);
    out.copy_(input.narrow(1, 0, hidden / 2));
  };
  ops.packed_sum = [&](const auto& down, const at::Tensor& map, const at::Tensor& routes,
                       double scale, const auto& output) {
    TORCH_CHECK(at::equal(routes, ids));
    auto sum = at::zeros_like(output, at::kFloat);
    int64_t next = 0;
    for (int64_t row = 0; row < tokens; ++row) {
      for (int64_t k = 0; k < top_k; ++k) {
        const auto dest = map[row][k].item<int>();
        if (ids[row][k].item<int>() < 0) {
          TORCH_CHECK(dest == -1);
        } else {
          TORCH_CHECK(dest == next++);
          sum[row].add_(down[dest]);
        }
      }
    }
    TORCH_CHECK(next == local_count);
    output.copy_(sum.mul(scale));
  };
  int preparations = 0;
  ops.prepare_packed_prefill = [&](const MoeRunnerConfig& c) {
    TORCH_CHECK(c.num_local_experts == config.num_local_experts && c.top_k == top_k);
    ++preparations;
  };
  make_marlin_moe_runner(config, ops, 1);
  auto replicated = config;
  replicated.num_local_experts = replicated.num_experts;
  make_marlin_moe_runner(replicated, ops, 1);
  TORCH_CHECK(preparations == 1);

  auto actual = at::empty_like(x);
  packed_marlin_moe_out(x, {weights, ids, {}}, quant, config, ops, 1, actual);
  TORCH_CHECK(projections == (local_count ? 2 : 0));
  auto expected = at::zeros_like(x, at::kFloat);
  auto activation = x.narrow(1, 0, hidden / 2).repeat({1, 2}).to(at::kFloat);
  for (int64_t k = 0; k < top_k; ++k) {
    auto partial = activation * (ids.select(1, k).unsqueeze(1) + 1) * weights.select(1, k).unsqueeze(1);
    expected.add_(partial.to(at::kBFloat16).to(at::kFloat));
  }
  TORCH_CHECK(at::equal(actual, expected.mul(*config.routed_scaling_factor).to(at::kBFloat16)));
}
} // namespace

int main() {
  try {
    MoeRunnerConfig config;
    config.num_experts = 12;
    config.num_local_experts = 4;
    config.hidden_size = 32;
    constexpr int64_t cache_bytes = 8 * 32 * 2;
    TORCH_CHECK(!expert_parallel_packs_prefill(config, 12, 2, cache_bytes));
    TORCH_CHECK(expert_parallel_packs_prefill(config, 13, 2, cache_bytes));
    TORCH_CHECK(expert_parallel_packs_prefill(config, 12, 4, cache_bytes));
    config.num_local_experts = config.num_experts;
    TORCH_CHECK(!expert_parallel_packs_prefill(config, 100, 4, cache_bytes));
    const auto ids = at::tensor({-1, 2, 0, -1, -1, -1, -1, -1, 1, -1, 3, 0}, at::kInt).view({3, 4});
    check(ids);
    check(at::full_like(ids, -1));
    check(ids.clamp_min(0));
    check(ids.narrow(0, 0, 1).narrow(1, 1, 1));
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
