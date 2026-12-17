#pragma once

#include "qvac_grid/layers/linear/linear.h"
#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/distributed/parallel_state.h"

#include <ATen/Functions.h>
#include <stdexcept>

// Dense full-matrix products are independent oracles for the sharded layers.
// Small integer FP32 operands make every result exactly representable.
inline void linear_collectives_checks(const std::shared_ptr<qvac_grid::NcclGroup>& group) {
  using namespace qvac_grid;
  initialize_model_parallel(group);
  const auto rank = group->rank(), world = group->world_size();
  const auto options = at::TensorOptions().device(at::kCUDA, group->devices().front()).dtype(at::kFloat);
  auto input = at::arange(24, options).reshape({2, 3, 4});
  auto weight = at::arange(32, options).reshape({8, 4});
  auto bias = at::arange(8, options);
  const auto equal = [](const at::Tensor& actual, const at::Tensor& expected) {
    if (!at::equal(actual, expected)) throw std::runtime_error("parallel linear collective mismatch");
  };
  LinearOptions o;
  o.device = options.device(); o.params_dtype = at::kFloat; o.tp_group = {rank, world};
  for (const bool skip_bias : {false, true}) {
    o.skip_bias_add = skip_bias;
    ColumnParallelLinear column(4, 8, o, true);
    column.param("weight").data.copy_(weight.chunk(world, 0).at(rank));
    column.param("bias").data.copy_(bias.chunk(world, 0).at(rank));
    auto expected = at::matmul(input, weight.t());
    if (!skip_bias) expected += bias;
    equal(column.forward(input), expected);

    // Merged outputs keep the rank-major all-gather order.
    MergedColumnParallelLinear merged(4, {4, 4}, o, true);
    std::vector<at::Tensor> rank_weights, rank_bias;
    for (std::int64_t r = 0; r < world; ++r) {
      rank_weights.push_back(at::cat({weight.narrow(0, r * 2, 2), weight.narrow(0, 4 + r * 2, 2)}));
      rank_bias.push_back(at::cat({bias.narrow(0, r * 2, 2), bias.narrow(0, 4 + r * 2, 2)}));
    }
    merged.param("weight").data.copy_(rank_weights.at(rank));
    merged.param("bias").data.copy_(rank_bias.at(rank));
    expected = at::matmul(input, at::cat(rank_weights).t());
    if (!skip_bias) expected += at::cat(rank_bias);
    equal(merged.forward(input), expected);

    for (const bool parallel_input : {false, true}) {
      RowParallelLinear row(4, 8, o, parallel_input, true);
      row.param("weight").data.copy_(weight.chunk(world, 1).at(rank));
      row.param("bias").data.copy_(bias);
      const auto local = input.chunk(world, -1).at(rank).contiguous();
      expected = at::matmul(input, weight.t());
      if (!skip_bias) expected += bias;
      equal(row.forward(parallel_input ? local : input), expected);
      auto partial = at::matmul(local, weight.chunk(world, 1).at(rank).t());
      if (!skip_bias && rank == 0) partial += bias;
      equal(row.forward(parallel_input ? local : input, true), partial);
      RowParallelLinear unreduced(4, 8, o, parallel_input, false);
      unreduced.param("weight").data.copy_(row.param("weight").data);
      unreduced.param("bias").data.copy_(bias);
      equal(unreduced.forward(parallel_input ? local : input), partial);
    }
  }
  // Layers may load logical shards without a communicator, but cannot run
  // a collective against a mismatched physical TP group.
  o.tp_group = {rank, world * 2};
  ColumnParallelLinear wrong(4, 8, o, true);
  bool rejected = false;
  try { (void)wrong.forward(input); }
  catch (const std::invalid_argument&) { rejected = true; }
  if (!rejected) throw std::runtime_error("mismatched linear TP group was accepted");
}
