// The mHC prenorm prewarm buckets:
// deepseek_v4_mhc_pre_token_count_representatives and
// deepseek_v4_mhc_pre_num_splits against precomputed expected values. Also the
// prefill graph buckets with the mHC size classes (mhc_size_class_boundaries):
// every live token count pads to a bucket with its own prenorm split count and
// fused-boundary path, and the all-reduce padded-replay limit
// (prefill_padded_replay_limit).
#include "qvac_grid/model_executor/decode_graph_schedule.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_hyperconnection.h"
#include "qvac_grid/model_executor/prefill_cuda_graph_runner.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <limits>
#include <set>
#include <string>
#include <tuple>
#include <vector>

namespace {

int failures = 0;

void expect(bool condition, const std::string& what) {
  if (!condition) {
    std::cerr << "FAILED: " << what << '\n';
    ++failures;
  }
}

void expect_buckets(std::int64_t max_num_tokens, std::int64_t hc_hidden_size,
                    std::int64_t sms, const std::vector<std::int64_t>& tokens,
                    const std::vector<std::int64_t>& splits) {
  const std::string label = "max_num_tokens=" + std::to_string(max_num_tokens) +
                            " hc_hidden_size=" + std::to_string(hc_hidden_size) +
                            " sms=" + std::to_string(sms);
  const std::vector<std::int64_t> got =
      qvac_grid::deepseek_v4_mhc_pre_token_count_representatives(
          max_num_tokens, hc_hidden_size, sms);
  expect(got == tokens, label + ": representatives");
  std::vector<std::int64_t> got_splits;
  for (const std::int64_t num_tokens : got)
    got_splits.push_back(
        qvac_grid::deepseek_v4_mhc_pre_num_splits(num_tokens, hc_hidden_size, sms));
  expect(got_splits == splits, label + ": split counts");
  // Every token count in range maps to a split count some bucket covers.
  const std::set<std::int64_t> covered(got_splits.begin(), got_splits.end());
  for (std::int64_t num_tokens = 1; num_tokens <= max_num_tokens; ++num_tokens) {
    if (!covered.count(qvac_grid::deepseek_v4_mhc_pre_num_splits(
            num_tokens, hc_hidden_size, sms))) {
      expect(false, label + ": token count " + std::to_string(num_tokens) + " not covered");
      break;
    }
  }
}

// The configuration an extend of `rows` tokens selects in MHC::pre and
// MHC::fused_post_pre: prenorm split count, fused (FMA) boundary, its
// small-row tile.
std::tuple<std::int64_t, bool, bool> mhc_class(std::int64_t rows, std::int64_t width,
                                               std::int64_t sms) {
  return {qvac_grid::mhc_pre_num_splits(rows, width, sms), rows <= 32, rows < 8};
}

void expect_prefill_classes(std::int64_t max_tokens, std::int64_t width, std::int64_t sms) {
  const std::string label = "prefill classes max=" + std::to_string(max_tokens) +
                            " width=" + std::to_string(width) + " sms=" + std::to_string(sms);
  const auto defaults = qvac_grid::generate_prefill_cuda_graph_batch_sizes(max_tokens);
  const auto merged = qvac_grid::merge_prefill_size_class_boundaries(
      defaults, qvac_grid::mhc_size_class_boundaries(max_tokens, width, sms));
  expect(!merged.empty() && merged.back() == defaults.back(), label + ": largest bucket kept");
  for (const std::int64_t bucket : defaults)
    expect(std::binary_search(merged.begin(), merged.end(), bucket),
           label + ": default bucket " + std::to_string(bucket) + " kept");
  std::int64_t crossed = 0;
  for (std::int64_t rows = 1; rows <= max_tokens; ++rows) {
    const std::int64_t bucket = qvac_grid::select_prefill_graph_bucket(merged, rows);
    const std::int64_t plain = qvac_grid::select_prefill_graph_bucket(defaults, rows);
    // Extra buckets only ever shrink the padding.
    expect(plain == 0 || (bucket != 0 && bucket <= plain),
           label + ": rows " + std::to_string(rows) + " lost its bucket");
    if (bucket != 0 && mhc_class(bucket, width, sms) != mhc_class(rows, width, sms)) {
      expect(false, label + ": rows " + std::to_string(rows) + " pad to bucket " +
                        std::to_string(bucket) + " of another class");
      break;
    }
    if (plain != 0 && mhc_class(plain, width, sms) != mhc_class(rows, width, sms)) ++crossed;
  }
  // The default buckets alone cross classes (5-7 rows pad to 8; step 256 above
  // 1024 tokens).
  expect(crossed > 0, label + ": default buckets cross a class");
}

}  // namespace

int main() {
  // merge_prefill_size_class_boundaries: sorted, unique, at most the largest
  // bucket, positive; no buckets stay no buckets.
  expect(qvac_grid::merge_prefill_size_class_boundaries({4, 8, 16}, {7, 20, 3, 8, -1, 0}) ==
             std::vector<std::int64_t>({3, 4, 7, 8, 16}),
         "merge boundaries");
  expect(qvac_grid::merge_prefill_size_class_boundaries({}, {5}).empty(), "merge without buckets");
  expect(qvac_grid::select_prefill_graph_bucket({4, 8, 16}, 5) == 8, "select bucket");
  expect(qvac_grid::select_prefill_graph_bucket({4, 8, 16}, 7) == 8, "select bucket at 2x");
  expect(qvac_grid::select_prefill_graph_bucket({8, 16}, 3) == 0, "select beyond 2x padding");
  expect(qvac_grid::select_prefill_graph_bucket({8, 16}, 17) == 0, "select above the largest");
  // Above the padded-replay limit a bucket serves exact fills only.
  expect(qvac_grid::select_prefill_graph_bucket({4, 8, 16}, 7, 8) == 8, "pad up to the limit");
  expect(qvac_grid::select_prefill_graph_bucket({4, 8, 16}, 9, 8) == 0, "no padding above it");
  expect(qvac_grid::select_prefill_graph_bucket({4, 8, 16}, 16, 8) == 16, "exact fill above it");
  // prefill_padded_replay_limit: V4 TP4 hidden rows (4096 bf16) on the
  // clipped 16 MiB custom all-reduce; one rank pads freely; NCCL-only groups
  // and row widths the custom all-reduce cannot take allow no padding.
  const std::int64_t unbounded = std::numeric_limits<std::int64_t>::max();
  expect(qvac_grid::prefill_padded_replay_limit(16 << 20, 8192) == 2048, "TP4 V4 replay limit");
  expect(qvac_grid::prefill_padded_replay_limit(unbounded, 8192) == unbounded, "one rank");
  expect(qvac_grid::prefill_padded_replay_limit(0, 8192) == 0, "NCCL only");
  expect(qvac_grid::prefill_padded_replay_limit(16 << 20, 8200) == 0, "unaligned rows");
  expect(qvac_grid::mhc_size_class_boundaries(8192, 16384, 132) ==
             std::vector<std::int64_t>({7, 32, 128, 192, 256, 320, 384, 448, 512, 576, 640,
                                        704, 768, 832, 896, 1024, 1152, 1408, 1664, 2112,
                                        2816, 4224, 8192}),
         "V4 mHC size-class boundaries");
  expect_prefill_classes(8192, 16384, 132);
  expect_prefill_classes(4096, 16384, 132);
  expect_prefill_classes(8192, 16384, 114);
  expect_prefill_classes(8192, 28672, 78);

  // DeepSeek-V4-Flash (hc_mult 4 x hidden 4096) on a 132-SM H100.
  const std::vector<std::int64_t> flash_splits{64, 44, 33, 26, 22, 18, 16, 14, 13, 12, 11,
                                               10, 9,  8,  7,  6,  5,  4,  3,  2,  1};
  expect_buckets(16384, 16384, 132,
                 {128, 192, 256, 320, 384, 448, 512, 576, 640, 704, 768, 832, 896, 1024,
                  1152, 1408, 1664, 2112, 2816, 4224, 16384},
                 flash_splits);
  expect_buckets(8192, 16384, 132,
                 {128, 192, 256, 320, 384, 448, 512, 576, 640, 704, 768, 832, 896, 1024,
                  1152, 1408, 1664, 2112, 2816, 4224, 8192},
                 flash_splits);
  expect_buckets(100, 16384, 132, {100}, {64});
  expect_buckets(1, 16384, 132, {1}, {64});
  // Another hidden size and SM count (the split cap is num_block_k / 4).
  expect_buckets(8192, 28672, 78,
                 {64, 128, 192, 256, 320, 384, 448, 512, 576, 704, 832, 960, 1216, 1664,
                  2496, 8192},
                 {78, 39, 26, 19, 15, 13, 11, 9, 8, 7, 6, 5, 4, 3, 2, 1});
  // Chunked prefill off (-1): one bucket, never a non-positive token count.
  expect(qvac_grid::deepseek_v4_mhc_pre_token_count_representatives(-1, 16384, 132) ==
             std::vector<std::int64_t>{1},
         "chunked prefill off");
  if (failures != 0) return 1;
  std::cout << "deepseek_v4_mhc_prewarm_smoke: ok\n";
  return 0;
}
