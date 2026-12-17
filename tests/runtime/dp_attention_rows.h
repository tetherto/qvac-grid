#pragma once
#include "qvac_grid/model_executor/forward_batch.h"
#include "qvac_grid/kernels/package_kernels.h"
#include <numeric>

// Included by the existing bounded fresh-process collective fixture. Every
// rank participates in the real NCCL operations, including empty DP slots.
inline void check_dp_rows(const std::shared_ptr<qvac_grid::NcclGroup>& tp,
                         const std::shared_ptr<qvac_grid::NcclGroup>& attention,
                         const qvac_grid::ParallelTopology& topology,
                         qvac_grid::PackageKernels& kernels) {
  using namespace qvac_grid;
  const auto rank = tp->rank(), dp = topology.attn_dp_rank(rank);
  DpAttentionConfig config{topology, rank};
  const auto stream = c10::cuda::getStreamFromPool(false, tp->devices().front());
  const c10::cuda::CUDAStreamGuard guard(stream);
  const auto check = [](const at::Tensor& actual, const at::Tensor& expected, const char* name) {
    if (!at::equal(actual.cpu(), expected.cpu())) throw std::runtime_error(name);
  };
  for (auto dtype : {at::kFloat, at::kBFloat16, at::kLong}) {
    const auto options = at::TensorOptions().device(at::kCUDA, tp->devices().front()).dtype(dtype);
    for (bool max_len : {false, true}) for (bool partial : {false, true}) {
      const auto width = topology.attn_tp_size();
      const auto local_rows = 3 * width;
      std::vector<std::int64_t> counts(topology.attn_dp_size(), local_rows);
      if (!max_len) for (std::int64_t slot = 0; slot < topology.attn_dp_size(); ++slot)
        counts[slot] = (slot % 3) * width;  // empty and unequal slots
      const auto global_rows = std::accumulate(counts.begin(), counts.end(), std::int64_t{0});
      // The large integer case detects an accidental floating-point reduction.
      const std::int64_t base = dtype == at::kLong ? (1LL << 54) : 0;
      auto value = [&](std::int64_t r) { return base + 8 * topology.attn_dp_rank(r) + (partial ? r + 1 : 1); };
      auto local = at::full({local_rows, 3}, value(rank), options);
      auto global = at::empty({global_rows, 3}, options);
      auto returned = at::empty_like(local);
      ForwardBatch batch;
      batch.global_num_tokens_gpu = at::tensor(counts, at::kLong).to(options.device());
      batch.dp_padding_mode = max_len ? DpPaddingMode::MAX_LEN : DpPaddingMode::SUM_LEN;
      auto expected_global = at::empty_like(global);
      std::int64_t offset = 0;
      for (std::int64_t slot = 0; slot < topology.attn_dp_size(); ++slot) {
        std::int64_t v = value(topology.scheduler_leader(slot));
        if (partial) {
          v = 0;
          for (auto r : topology.attn_tp_ranks(topology.scheduler_leader(slot))) v += value(r);
        }
        expected_global.narrow(0, offset, counts[slot]).fill_(v);
        offset += counts[slot];
      }
      auto expected_local = at::zeros_like(local);
      offset = std::accumulate(counts.begin(), counts.begin() + dp, std::int64_t{0});
      expected_local.narrow(0, 0, counts[dp]).copy_(expected_global.narrow(0, offset, counts[dp]));
      auto forward = [&] {
        if (partial) dp_gather_partial(global, local, batch, config, *tp, *attention, &kernels);
        else dp_gather_replicate(global, local, batch, config, *tp, *attention, &kernels);
        dp_scatter(returned, global, batch, config, &kernels);
      };
      forward();  // compile/load before capture
      check(global, expected_global, "DP eager gather mismatch");
      check(returned, expected_local, "DP eager scatter/padding mismatch");
      batch.dp_local_start_pos = at::Tensor{}; batch.dp_local_num_tokens = at::Tensor{};
      local.fill_(value(rank));
      at::cuda::CUDAGraph graph;
      graph.capture_begin(); forward(); graph.capture_end();
      for (int replay = 0; replay < 3; ++replay) {
        local.fill_(value(rank)); global.fill_(-1); returned.fill_(-1);
        graph.replay();
        check(global, expected_global, "DP graph gather mismatch");
        check(returned, expected_local, "DP graph scatter/padding mismatch");
      }
      // Device offsets must be recomputed on replay, not frozen at warmup.
      // Rotate counts without changing global capacity or collective order.
      if (!max_len && topology.attn_dp_size() > 1) {
        auto rotated = counts;
        std::rotate(rotated.begin(), rotated.begin() + 1, rotated.end());
        batch.global_num_tokens_gpu.copy_(at::tensor(rotated, at::kLong).to(options.device()));
        local.fill_(value(rank)); graph.replay();
        offset = 0;
        for (std::int64_t slot = 0; slot < topology.attn_dp_size(); ++slot) {
          std::int64_t v = value(topology.scheduler_leader(slot));
          if (partial) { v = 0; for (auto r : topology.attn_tp_ranks(topology.scheduler_leader(slot))) v += value(r); }
          expected_global.narrow(0, offset, rotated[slot]).fill_(v);
          offset += rotated[slot];
        }
        expected_local.zero_();
        offset = std::accumulate(rotated.begin(), rotated.begin() + dp, std::int64_t{0});
        expected_local.narrow(0, 0, rotated[dp]).copy_(expected_global.narrow(0, offset, rotated[dp]));
        check(global, expected_global, "DP dynamic graph gather offsets mismatch");
        check(returned, expected_local, "DP dynamic graph scatter offsets mismatch");
      }
    }
    if (topology.attn_tp_size() == 1 && topology.attn_dp_size() >= 4) {
      // Exercise every possible owner mask of each captured size. Give each
      // rank and verify row a distinct payload, and change it on every replay.
      const auto shards = topology.attn_dp_size();
      for (int active = 1; active <= shards / 2; active *= 2) {
        ForwardBatch fixed, live;
        fixed.forward_mode = ForwardMode::TARGET_VERIFY;
        fixed.batch_size = 1;
        fixed.input_ids = at::zeros({8}, options.dtype(at::kLong));
        fixed.init_dp_graph_counts(config, 8, 8);
        fixed.init_compact_verify_counts(config, active);
        const auto row_ids = at::arange(24, options).reshape({8, 3});
        auto local = at::zeros_like(row_ids);
        auto global = at::empty({active * 8, 3}, options);
        auto output = at::empty_like(local);
        auto forward = [&] {
          dp_gather_replicate(global, local, fixed, config, *tp, *attention, &kernels);
          dp_scatter(output, global, fixed, config, &kernels);
        };
        forward();
        at::cuda::CUDAGraph graph;
        graph.capture_begin();
        forward();
        graph.capture_end();
        std::vector<std::int64_t> counts(shards);
        std::fill(counts.end() - active, counts.end(), 8);
        int replay = 0;
        do {
          // The sign alternates. All finite payloads fit exactly in BF16.
          const auto sign = (replay++ % 2 == 0) ? 1 : -1;
          const auto payload = [&](int owner) { return (row_ids + 24 * owner + 1) * sign; };
          if (counts[dp] == 0) local.fill_(-211);
          else local.copy_(payload(dp));
          global.fill_(-222);
          output.fill_(-233);
          live.global_num_tokens_gpu = at::tensor(counts, at::kLong).to(options.device());
          live.global_num_tokens_for_logprob_gpu = live.global_num_tokens_gpu;
          fixed.stage_compact_verify_counts(live, dp, active > 1);
          graph.replay();
          std::vector<at::Tensor> expected;
          for (int owner = 0; owner < shards; ++owner) {
            if (counts[owner]) expected.push_back(payload(owner));
          }
          check(global, at::cat(expected), "compact verify gather changed rank or row order");
          check(output, counts[dp] ? local : at::zeros_like(local), "compact verify scatter changed live or idle rows");
        } while (std::next_permutation(counts.begin(), counts.end()));
        if (rank == 0)
          std::cout << "compact verify masks " << shards << " " << active << " " << replay << "\n";
      }
    }
    // Partial MLP output reduction returns identical local rows to every
    // attention rank, including the in-place intermediate reduce-scatter.
    auto input = at::arange(topology.tp_size() * 6, options).remainder(4)
        .reshape({topology.tp_size() * 2, 3}) + rank;
    auto output = at::empty({topology.attn_tp_size() * 2, 3}, options);
    auto expected = (at::arange(topology.tp_size() * 6, options).remainder(4) * topology.tp_size()
        + topology.tp_size() * (topology.tp_size() - 1) / 2).reshape({topology.tp_size() * 2, 3})
        .narrow(0, dp * output.size(0), output.size(0)).clone();
    auto original = input.clone();
    dp_reduce_scatter_tensor(output, input, config, *tp, *attention);
    check(output, expected, "DP reduce-scatter mismatch");
    input.copy_(original);
    at::cuda::CUDAGraph graph;
    graph.capture_begin(); dp_reduce_scatter_tensor(output, input, config, *tp, *attention); graph.capture_end();
    for (int replay = 0; replay < 3; ++replay) {
      input.copy_(original); output.fill_(-1); graph.replay();
      check(output, expected, "DP reduce-scatter graph mismatch");
    }
  }
}
