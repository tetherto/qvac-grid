// speculative_dp_padded_requests against ForwardBatch::prepare_mlp_sync_batch
// (itself checked by dp_forward_batch_differential): a speculative window
// built with the helper's rows is exactly the MLP-synchronized batch, so
// prepare adds no rows and every shard agrees on the padded layout. Covers
// idle and unequal shards, MAX_LEN and SUM_LEN, attention TP 1 and 2.
#include "qvac_grid/model_executor/forward_batch.h"
#include "qvac_grid/layers/dp_attention.h"
#include "qvac_grid/speculative/dspark_phase_input.h"
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
using namespace qvac_grid;
namespace {
void require(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error(what);
}
ForwardBatch window(std::int64_t rows, std::int64_t width) {
  ForwardBatch b;
  b.forward_mode = rows ? ForwardMode::TARGET_VERIFY : ForwardMode::IDLE;
  b.device = at::kCPU;
  b.batch_size = rows;
  b.input_ids = at::arange(rows * width, at::kLong) + 7;
  b.positions = at::arange(rows * width, at::kLong);
  b.out_cache_loc = at::arange(rows * width, at::kLong) + 3;
  b.req_pool_indices = at::arange(rows, at::kLong) + 1;
  b.seq_lens = at::full({rows}, 9, at::kLong);
  b.seq_lens_cpu.assign(rows, 9);
  b.seq_lens_sum = rows * 9;
  for (std::int64_t i = 0; i < rows; ++i) b.req_pool_indices_cpu.push_back(i + 1);
  b.spec_info = std::make_shared<DSparkPhaseInput>(width);
  return b;
}
}  // namespace

int main() {
  try {
    std::int64_t cases = 0;
    for (const auto& [tp, dp] : std::vector<std::pair<int, int>>{{4, 4}, {8, 8}, {4, 2}, {8, 4}}) {
      const std::vector<std::vector<std::int64_t>> shapes = dp == 2
          ? std::vector<std::vector<std::int64_t>>{{1, 0}, {3, 3}, {8, 1}, {0, 5}}
          : dp == 4 ? std::vector<std::vector<std::int64_t>>{{1, 0, 0, 0}, {2, 2, 2, 2}, {8, 1, 1, 0}, {5, 3, 0, 7}}
                    : std::vector<std::vector<std::int64_t>>{{1, 0, 0, 0, 0, 0, 0, 0},
                          {4, 4, 4, 4, 4, 4, 4, 4}, {16, 1, 0, 0, 2, 0, 0, 3}};
      for (const std::int64_t width : {2, 4, 6}) {
        for (const auto& requests : shapes) {
          for (int rank = 0; rank < tp; ++rank) {
            DpAttentionConfig config{ParallelTopology(tp, dp), rank, 128};
            config.speculative = true;
            const auto attn_tp = config.topology.attn_tp_size();
            // Tokens are aligned to attention TP; windows that do not divide
            // are rejected by the helper rather than silently truncated.
            bool aligned = true;
            for (const auto n : requests) aligned &= ((n * width + attn_tp - 1) / attn_tp * attn_tp) % width == 0;
            if (!aligned) continue;
            const auto rows = speculative_dp_padded_requests(requests, width, config);
            const auto live = requests[config.topology.attn_dp_rank(rank)];
            require(rows >= live, "padded rows cover the live requests");
            auto b = window(live ? rows : 0, width);
            b.init_speculative_mlp_sync_fields(requests, requests, false);
            const auto before = b.num_tokens();
            b.prepare_mlp_sync_batch(config, 1, nullptr);
            if (live) {
              require(b.num_tokens() == before && b.batch_size == rows,
                      "a pre-padded window gains no MLP-sync rows");
              require(*b.original_batch_size == rows && *b.original_num_tokens == before,
                      "prepare records the pre-padded rows as real");
            } else {
              require(b.batch_size * width == b.num_tokens() &&
                      (b.batch_size == rows || b.batch_size == 0),
                      "an idle shard pads to its peers' synchronized rows");
            }
            ++cases;
          }
        }
      }
    }
    // Rejections: no shard counts, a zero width, a misaligned window.
    DpAttentionConfig config{ParallelTopology(4, 2), 0, 128};
    bool rejected = false;
    try { (void)speculative_dp_padded_requests({}, 4, config); } catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "empty shard counts are rejected");
    rejected = false;
    try { (void)speculative_dp_padded_requests(std::vector<std::int64_t>{1, 1}, 3, config); }
    catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "a window that attention-TP alignment splits is rejected");

    // dp_uniform_live_rows: live-request rows of whole windows; the padding
    // that MLP sync, a graph bucket or the DSpark sink adds (request slot 0)
    // reads 0, on busy and idle shards alike.
    const auto rows_of = [](const at::Tensor& t) {
      return std::vector<std::int64_t>(t.data_ptr<std::int64_t>(), t.data_ptr<std::int64_t>() + t.numel());
    };
    {
      auto b = window(4, 2);
      b.req_pool_indices = at::tensor(std::vector<std::int64_t>{3, 0, 5, 0}, at::kLong);
      const auto live = dp_uniform_live_rows(b);
      require(live.defined() && live.sizes() == at::IntArrayRef({8, 1}) &&
              rows_of(live.contiguous()) == std::vector<std::int64_t>{1, 1, 0, 0, 1, 1, 0, 0},
              "live rows expand each request's flag over its window");
      b.forward_mode = ForwardMode::EXTEND;
      require(!dp_uniform_live_rows(b).defined(), "extend rows are not whole windows");
      b.forward_mode = ForwardMode::TARGET_VERIFY;
      b.input_ids = at::arange(7, at::kLong);
      require(!dp_uniform_live_rows(b).defined(), "a ragged row count has no window mask");
    }
    {
      // A busy shard below its peers: prepare_mlp_sync_batch pads requests
      // with slot 0 (MAX_LEN), an idle shard is all padding.
      DpAttentionConfig dp8{ParallelTopology(8, 8), 0, 128};
      dp8.speculative = true;
      std::vector<std::int64_t> requests{2, 4, 0, 1, 3, 4, 2, 4};
      auto busy = window(2, 3);
      busy.init_speculative_mlp_sync_fields(requests, requests, false);
      busy.prepare_mlp_sync_batch(dp8, 1, nullptr);
      require(busy.dp_padding_mode == DpPaddingMode::MAX_LEN && busy.batch_size == 4,
              "the busy shard pads to the widest shard");
      require(rows_of(dp_uniform_live_rows(busy).contiguous()) ==
                  std::vector<std::int64_t>{1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0},
              "MLP-sync padding rows of a busy shard are not live");
      DpAttentionConfig idle_rank = dp8;
      idle_rank.tp_rank = 2;
      auto idle = window(0, 3);
      idle.init_speculative_mlp_sync_fields(requests, requests, false);
      idle.prepare_mlp_sync_batch(idle_rank, 1, nullptr);
      const auto idle_live = dp_uniform_live_rows(idle);
      require(idle_live.defined() && idle_live.numel() == 12 && idle_live.sum().item<std::int64_t>() == 0,
              "an idle shard's synchronized rows are all padding");
    }
    std::cout << "speculative DP rows pass (" << cases << " shard layouts)\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}
