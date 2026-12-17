#pragma once
#include "qvac_grid/layers/linear/linear.h"

// Full-matrix products are independent oracles for the ordinary column
// gather/row reduction. Different shard lengths and values make accidental
// parent-TP communication fail even when every attention group has the same
// geometry. The process TP group remains installed throughout.
inline void check_dp_linears(const std::shared_ptr<qvac_grid::NcclGroup>& tp,
    const std::shared_ptr<qvac_grid::NcclGroup>& attention,
    const qvac_grid::ParallelTopology& topology) {
  using namespace qvac_grid;
  initialize_model_parallel(tp);
  const auto stream = c10::cuda::getStreamFromPool(false, tp->devices().front());
  const c10::cuda::CUDAStreamGuard guard(stream);
  const auto equal = [](const at::Tensor& a, const at::Tensor& b) {
    TORCH_CHECK(at::equal(a, b), "DP projection differs from full-matrix product");
  };
  for (const auto dtype : {at::kFloat, at::kBFloat16}) {
    // Alternate subgroup, explicit parent and legacy logical parent. A
    // subgroup must never replace or change the process-wide TP group.
    for (int binding = 0; binding < 3; ++binding) {
      const auto group = binding == 0 ? attention : tp;
      const auto rank = group->rank(), world = group->world_size();
      const auto slot = binding == 0 ? topology.attn_dp_rank(tp->rank()) : 0;
      const auto options = at::TensorOptions().device(at::kCUDA, tp->devices().front()).dtype(dtype);
      auto weight = (at::arange(128, options).remainder(3) - 1).reshape({16, 8});
      auto bias = at::arange(16, options).remainder(3) - 1;
      for (int load = 0; load < 3; ++load) {
        const auto rows = (slot + load) % 3;
        auto input = (at::arange(rows * 16, options).remainder(3) - 1 + slot % 2).reshape({rows, 2, 8});
        for (const bool skip_bias : {false, true}) {
          LinearOptions o;
          o.device = options.device();
          o.params_dtype = dtype;
          o.skip_bias_add = skip_bias;
          o.tp_group = {rank, world, binding == 2 ? nullptr : group};
          ColumnParallelLinear column(8, 16, o, true);
          auto& cw = column.param("weight");
          cw.weight_loader(cw, weight, std::monostate{});
          auto& cb = column.param("bias");
          cb.weight_loader(cb, bias, std::monostate{});

          MergedColumnParallelLinear merged(8, {8, 8}, o, true);
          auto& mw = merged.param("weight");
          auto& mb = merged.param("bias");
          for (std::int64_t shard = 0; shard < 2; ++shard) {
            mw.weight_loader(mw, weight.narrow(0, shard * 8, 8), shard);
            mb.weight_loader(mb, bias.narrow(0, shard * 8, 8), shard);
          }
          std::vector<at::Tensor> merged_weights, merged_biases;
          for (std::int64_t r = 0; r < world; ++r) {
            merged_weights.push_back(at::cat({weight.narrow(0, r * 8 / world, 8 / world),
                weight.narrow(0, 8 + r * 8 / world, 8 / world)}));
            merged_biases.push_back(at::cat({bias.narrow(0, r * 8 / world, 8 / world),
                bias.narrow(0, 8 + r * 8 / world, 8 / world)}));
          }
          const auto merged_weight = at::cat(merged_weights);
          const auto merged_bias = at::cat(merged_biases);
          for (const bool parallel_input : {false, true}) {
            RowParallelLinear row(8, 16, o, parallel_input, true);
            RowParallelLinear unreduced(8, 16, o, parallel_input, false);
            for (auto* layer : {&row, &unreduced}) {
              auto& rw = layer->param("weight");
              rw.weight_loader(rw, weight, std::monostate{});
              auto& rb = layer->param("bias");
              rb.weight_loader(rb, bias, std::monostate{});
            }
            const auto run = [&] {
              const auto local = input.narrow(-1, rank * 8 / world, 8 / world).contiguous();
              return std::vector<at::Tensor>{column.forward(input), merged.forward(input),
                  row.forward(parallel_input ? local : input),
                  row.forward(parallel_input ? local : input, true),
                  unreduced.forward(parallel_input ? local : input)};
            };
            const auto check = [&](const std::vector<at::Tensor>& actual) {
              auto full = at::matmul(input, weight.t());
              auto reordered = at::matmul(input, merged_weight.t());
              auto partial = at::matmul(input.narrow(-1, rank * 8 / world, 8 / world),
                  weight.narrow(1, rank * 8 / world, 8 / world).t());
              if (!skip_bias) {
                full += bias;
                reordered += merged_bias;
                if (rank == 0) partial += bias;
              }
              equal(actual[0], full);
              equal(actual[1], reordered);
              equal(actual[2], full);
              equal(actual[3], partial);
              equal(actual[4], partial);
            };
            check(run());
            // Warm all GEMM/collective variants before capture, then change
            // inputs while preserving the graph's storage/shape contracts.
            (void)run();
            stream.synchronize();
            at::cuda::CUDAGraph graph;
            graph.capture_begin();
            const auto captured = run();
            graph.capture_end();
            for (int replay = 0; replay < 2; ++replay) {
              input.add_(1);
              graph.replay();
              stream.synchronize();
              check(captured);
            }
          }
        }
      }
    }
  }
}
