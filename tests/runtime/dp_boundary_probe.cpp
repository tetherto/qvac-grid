#include "qvac_grid/layers/layer_boundary/ops.h"
#include "qvac_grid/model_executor/forward_batch.h"
#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/entrypoints/http_json.h"
#include <ATen/Parallel.h>
#include <iostream>

using namespace qvac_grid;
using namespace qvac_grid::layer_boundary;
using V = json::Value;

void checks() {
  auto group = NcclGroup::create_process_group(0, 0, 1, ncclUniqueId{});
  DpAttentionConfig config{ParallelTopology(1), 0};
  RowContext context{config, *group, *group, nullptr, 5};
  auto value = at::arange(15, at::kFloat).reshape({5, 3});
  auto residual = at::ones_like(value);
  auto [copy, residual_view] = tp_slice(value, residual, context);
  TORCH_CHECK(at::equal(copy, value) && !copy.is_alias_of(value));
  TORCH_CHECK(residual_view.is_alias_of(residual));
  auto empty = value.narrow(0, 0, 0);
  auto [empty_out, empty_residual] = tp_reduce_scatter(empty, residual, context);
  TORCH_CHECK(empty_out.is_same(empty) && empty_residual.is_same(empty));
  ForwardBatch batch;
  batch.global_num_tokens_gpu = at::tensor({std::int64_t{3}}, at::kLong);
  auto local = to_dp_local(DpReturn::SCATTER, value, batch, context);
  auto expected = at::zeros_like(value);
  expected.narrow(0,0,3).copy_(value.narrow(0,0,3));
  TORCH_CHECK(at::equal(local, expected));
  TORCH_CHECK(move_rows(value, {}, {}, batch, context).is_same(value));
}

V run(const V& test) {
  const auto dp = test.at("dp").integer(), cp = test.at("cp").integer(), tp = test.at("tp").integer();
  const auto layout = [&](std::int64_t bits) {
    Layout result;
    for (auto axis : {TokenAxis::ATTN_DP, TokenAxis::ATTN_CP, TokenAxis::ATTN_TP})
      if (bits & static_cast<int>(axis)) result.sharded |= Layout::sharded_over({axis}, dp, cp, tp).sharded;
    return result;
  };
  try {
    V::Array moves;
    for (auto move : row_moves(layout(test.at("from").integer()), layout(test.at("to").integer())))
      moves.emplace_back(static_cast<std::int64_t>(move));
    return V(V::Object{{"moves", V(std::move(moves))}});
  } catch (const std::invalid_argument&) {
    return V(V::Object{{"error", V(true)}});
  }
}
int main() {
  try {
    at::set_num_threads(1);
    checks();
    std::string line;
    while (std::getline(std::cin, line))
      std::cout << http_json::serialize_json(run(json::parse(line))) << '\n';
  } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
