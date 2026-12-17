// The late-layer DP counts, entry and exit, and the MLP-sync late-layer row
// exchange on host tensors: the TP CPU-group exchange, the counts the late
// layers read, the batch's late-layer DP layout and its restoration, and
// late_layer_num_tokens' tail rows.
#include "qvac_grid/layers/attention/attention_backend.h"
#include "qvac_grid/model_executor/forward_batch.h"
#include "qvac_grid/models/deepseek_v41/deepseek_v41_late_layer.h"
#include "qvac_grid/models/deepseek_v41/deepseek_v41_late_layer_dp.h"

#include <iostream>
#include <stdexcept>
#include <vector>

using namespace qvac_grid;
using Counts = std::vector<std::int64_t>;

namespace {
// A backend reporting fixed late-layer rows.
struct LateRowsBackend final : AttentionBackend {
  std::optional<std::int64_t> rows;
  std::optional<std::int64_t> late_layer_num_tokens(const ForwardBatch&) const override { return rows; }
};
// One extend request of `n` rows on this shard, gathered counts `counts`.
ForwardBatch extend_batch(std::int64_t n, const Counts& counts, bool extend_in_batch) {
  ForwardBatch b;
  b.forward_mode = ForwardMode::EXTEND;
  b.is_extend_in_batch = extend_in_batch;
  b.batch_size = 1;
  b.input_ids = at::arange(n, at::kLong);
  b.positions = at::arange(n, at::kLong);
  b.req_pool_indices = at::ones({1}, at::kLong);
  b.req_pool_indices_cpu = {1};
  b.seq_lens = at::full({1}, n, at::kLong);
  b.seq_lens_cpu = {n};
  b.seq_lens_sum = n;
  b.out_cache_loc = at::arange(n, at::kLong);
  b.extend_num_tokens = n;
  b.extend_seq_lens = at::full({1}, n, at::kInt);
  b.extend_prefix_lens = at::zeros({1}, at::kInt);
  b.extend_seq_lens_cpu = std::vector<std::int32_t>{static_cast<std::int32_t>(n)};
  b.extend_prefix_lens_cpu = std::vector<std::int32_t>{0};
  b.extend_logprob_start_lens_cpu = std::vector<std::int32_t>{0};
  b.global_num_tokens_cpu = counts;
  b.global_num_tokens_for_logprob_cpu = counts;
  b.global_num_tokens_gpu = at::tensor(counts, at::kLong);
  b.mark_forward_metadata_ready();
  return b;
}
}  // namespace

int main() {
  try {
    const auto check = [](bool condition, const char* what) {
      if (!condition) throw std::runtime_error(what);
    };
    const auto host_counts = [](const Counts& counts) {
      return at::tensor(counts, at::TensorOptions().dtype(at::kLong));
    };
    // DP4 over TP4 (attention TP 1); this is TP rank 2.
    DeepseekV4DpAttention dp;
    dp.config.topology = ParallelTopology(4, 4, 1);
    dp.config.tp_rank = 2;

    // prepare_mlp_sync_batch exchanges every rank's late rows over the TP
    // CPU group when an extend is in the batch, and only then.
    {
      LateRowsBackend backend;
      backend.rows = 4;
      Counts sent;
      const TpCpuAllGather group = [&](std::int64_t rows) {
        sent.push_back(rows);
        return Counts{3, 0, rows, 5};
      };
      auto prepared = extend_batch(7, {300, 0, 7, 5}, true);
      prepared.prepare_mlp_sync_batch(dp.config, 1, nullptr, 0, {}, false, &backend, &group);
      check(sent == Counts{4} && prepared.global_late_layer_num_tokens_cpu == Counts({3, 0, 4, 5}),
            "prepare_mlp_sync_batch must exchange the late rows over the TP CPU group");
      auto decode_only = extend_batch(7, {300, 0, 7, 5}, false);
      decode_only.prepare_mlp_sync_batch(dp.config, 1, nullptr, 0, {}, false, &backend, &group);
      check(sent.size() == 1 && !decode_only.global_late_layer_num_tokens_cpu,
            "no late-row exchange without an extend in the batch");
      backend.rows.reset();
      auto no_tail = extend_batch(7, {300, 0, 7, 5}, true);
      no_tail.prepare_mlp_sync_batch(dp.config, 1, nullptr, 0, {}, false, &backend, &group);
      check(sent.size() == 1 && !no_tail.global_late_layer_num_tokens_cpu,
            "no late-row exchange when the backend has no late layers");
      backend.rows = 4;
      bool rejected = false;
      auto missing = extend_batch(7, {300, 0, 7, 5}, true);
      try { missing.prepare_mlp_sync_batch(dp.config, 1, nullptr, 0, {}, false, &backend, nullptr); }
      catch (const std::logic_error&) { rejected = true; }
      check(rejected, "a late-row exchange without the TP CPU group must be rejected");
      rejected = false;
      const TpCpuAllGather short_group = [](std::int64_t rows) { return Counts{rows, rows}; };
      auto mismatched = extend_batch(7, {300, 0, 7, 5}, true);
      try { mismatched.prepare_mlp_sync_batch(dp.config, 1, nullptr, 0, {}, false, &backend, &short_group); }
      catch (const std::logic_error&) { rejected = true; }
      check(rejected, "an exchange without one TP rank per DP rank must be rejected");
    }

    ForwardBatch batch;
    batch.global_num_tokens_cpu = Counts{300, 0, 7, 5};
    batch.global_num_tokens_padded_cpu = batch.global_num_tokens_cpu;
    batch.global_num_tokens_for_logprob_cpu = Counts{1, 0, 1, 5};
    batch.global_num_tokens_gpu = host_counts(*batch.global_num_tokens_cpu);
    batch.global_num_tokens_for_logprob_gpu = host_counts(*batch.global_num_tokens_for_logprob_cpu);
    batch.global_dp_buffer_len = 312;
    batch.dp_padding_mode = DpPaddingMode::SUM_LEN;
    batch.dp_local_start_pos = at::tensor(300, at::TensorOptions().dtype(at::kLong));
    batch.dp_local_num_tokens = at::tensor(7, at::TensorOptions().dtype(at::kLong));
    batch.global_num_token_non_padded_cpu = 7;
    batch.global_num_token_non_padded = at::tensor(7, at::TensorOptions().dtype(at::kInt));
    batch.num_token_non_padded = batch.global_num_token_non_padded;

    bool rejected = false;
    try { (void)deepseek_v41_late_layer_dp_counts(batch, 4, dp); }
    catch (const std::logic_error&) { rejected = true; }
    check(rejected, "late-layer counts without the prepare exchange must be rejected");
    batch.global_late_layer_num_tokens_cpu = Counts{3, 0, 4, 5};
    const auto counts = deepseek_v41_late_layer_dp_counts(batch, 4, dp);
    check(counts && *counts == Counts({3, 0, 4, 5}),
          "late-layer counts are not every rank's exchanged tail rows");
    rejected = false;
    try { (void)deepseek_v41_late_layer_dp_counts(batch, 5, dp); }
    catch (const std::logic_error&) { rejected = true; }
    check(rejected, "exchanged rows differing from this forward's tail must be rejected");
    batch.global_late_layer_num_tokens_cpu = Counts{300, 0, 7, 5};
    check(!deepseek_v41_late_layer_dp_counts(batch, 7, dp),
          "late-layer counts equal to the early counts must keep the early layout");

    const auto early_gpu = batch.global_num_tokens_gpu;
    auto saved = deepseek_v41_enter_late_layer_dp(batch, *counts, dp);
    check(*batch.global_num_tokens_cpu == *counts && *batch.global_num_tokens_padded_cpu == *counts &&
              *batch.global_num_tokens_for_logprob_cpu == *counts,
          "late-layer host counts not installed");
    check(batch.global_num_tokens_gpu.equal(host_counts(*counts)) &&
              batch.global_num_tokens_for_logprob_gpu.is_same(batch.global_num_tokens_gpu) &&
              early_gpu.equal(host_counts({300, 0, 7, 5})),
          "late-layer device counts must be fresh storage");
    check(batch.global_dp_buffer_len == 12 && batch.dp_padding_mode == DpPaddingMode::SUM_LEN &&
              !batch.dp_local_start_pos.defined() && !batch.dp_local_num_tokens.defined(),
          "late-layer DP buffer/padding not installed");
    check(batch.global_num_token_non_padded_cpu == 4 &&
              batch.global_num_token_non_padded.item<std::int32_t>() == 4 &&
              batch.num_token_non_padded.is_same(batch.global_num_token_non_padded),
          "late-layer non-padded bound not clamped to the local tail rows");
    deepseek_v41_exit_late_layer_dp(batch, std::move(saved));
    check(*batch.global_num_tokens_cpu == Counts({300, 0, 7, 5}) &&
              *batch.global_num_tokens_for_logprob_cpu == Counts({1, 0, 1, 5}) &&
              batch.global_num_tokens_gpu.is_same(early_gpu) && batch.global_dp_buffer_len == 312 &&
              batch.dp_local_start_pos.item<std::int64_t>() == 300 &&
              batch.global_num_token_non_padded_cpu == 7 &&
              batch.global_num_token_non_padded.item<std::int32_t>() == 7,
          "early DP layout not restored after the late layers");

    // Local-only counts (one entry) need no peer exchange.
    ForwardBatch local;
    local.global_num_tokens_cpu = Counts{9};
    check(deepseek_v41_late_layer_dp_counts(local, 4, dp) == Counts{4},
          "local-only late-layer counts");

    // late_layer_num_tokens from the extend lengths equals the layout's rows.
    const Counts extend{5, 300, 1, 128};
    const Counts lengths{9, 300, 40, 600};
    for (const auto& whole : {std::vector<bool>{}, std::vector<bool>{false, true, false, false}}) {
      const auto layout = deepseek_v41_late_layer_layout(lengths, extend, 128, whole);
      check(deepseek_v41_late_layer_tail_rows(extend, 128, whole) ==
                static_cast<std::int64_t>(layout.rows.size()),
            "late-layer tail rows differ from the late-layer layout");
    }
    check(deepseek_v41_late_layer_tail_rows(extend, 128) == 5 + 128 + 1 + 128,
          "late-layer tail rows must keep each request's last window rows");
    std::cout << "V4.1 late-layer DP exchange, counts, layout entry/restoration and tail rows pass\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
