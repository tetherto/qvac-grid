#include "qvac_grid/models/deepseek_v4/deepseek_v4_dspark.h"

#include <ATen/ATen.h>

#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

at::Tensor logits(std::initializer_list<std::int64_t> winners) {
  at::Tensor result = at::zeros(
      {static_cast<std::int64_t>(winners.size()), 8},
      at::TensorOptions().dtype(at::kFloat));
  std::int64_t row = 0;
  for (const auto winner : winners) result[row++][winner] = 20.0;
  return result;
}

void require(bool value, const char* message) {
  if (!value) throw std::runtime_error(message);
}

// Verify-window metadata for `batch` requests with block gamma + 1, laid out
// request-major like make_dsv4_attn_metadata_batch (CPU tensors only).
qvac_grid::DSV4AttnMetadata verify_metadata(std::int64_t batch,
                                      std::int64_t window) {
  const auto i32 = at::TensorOptions().dtype(at::kInt);
  const auto i64 = at::TensorOptions().dtype(at::kLong);
  const std::int64_t bucket = batch * window;
  at::Tensor prefix = at::arange(batch, i64) * 100 + 7;
  at::Tensor positions = (prefix.unsqueeze(1) + at::arange(window, i64))
                             .flatten().to(at::kInt);
  qvac_grid::DSV4AttnMetadata metadata;
  metadata.batch_size = batch;
  metadata.block_size = window;
  metadata.graph_bucket = bucket;
  metadata.c4_phase = 3;
  metadata.c128_graph_regime = 1;
  metadata.prefix_lens = prefix;
  metadata.request_slots = at::arange(batch, i64).repeat_interleave(window);
  metadata.positions_causal = positions;
  metadata.seq_lens_causal = positions + 1;
  metadata.raw_out_loc = positions.to(at::kLong) * 2;
  metadata.page_table = at::arange(bucket * 4, i32).view({bucket, 4});
  metadata.swa_out_cache_loc = positions * 3;
  metadata.swa_page_indices =
      at::arange(bucket * 128, i32).view({bucket, 1, 128});
  metadata.swa_topk_lengths = positions + 1;
  metadata.c4_boundary_rows = at::empty({0}, i64);
  return metadata;
}

// The draft keeps the first query_token_num columns of every request's verify
// window.
void check_draft_query_metadata() {
  constexpr std::int64_t kBatch = 3;
  constexpr std::int64_t kGamma = 4;
  const qvac_grid::DSV4AttnMetadata verify = verify_metadata(kBatch, kGamma + 1);
  const qvac_grid::DSV4AttnMetadata same =
      qvac_grid::dspark_draft_query_metadata(verify, kGamma + 1);
  require(same.block_size == kGamma + 1 &&
              same.positions_causal.data_ptr() ==
                  verify.positions_causal.data_ptr(),
          "sample_from_anchor=false must alias the verify window");
  const qvac_grid::DSV4AttnMetadata draft =
      qvac_grid::dspark_draft_query_metadata(verify, kGamma);
  require(draft.batch_size == kBatch && draft.block_size == kGamma &&
              draft.graph_bucket == kBatch * kGamma &&
              draft.c4_phase == 3 && draft.c128_graph_regime == 1,
          "draft metadata geometry mismatch");
  require(draft.prefix_lens.equal(verify.prefix_lens),
          "prefix lengths are per request and must be shared");
  const auto expect_rows = [&](const at::Tensor& full, const at::Tensor& cut,
                               const char* message) {
    std::vector<std::int64_t> shape(full.sizes().begin(), full.sizes().end());
    std::vector<std::int64_t> split{kBatch, kGamma + 1};
    split.insert(split.end(), shape.begin() + 1, shape.end());
    shape.front() = kBatch * kGamma;
    at::Tensor expected =
        full.view(split).narrow(1, 0, kGamma).reshape(shape);
    require(cut.is_contiguous() && cut.sizes() == expected.sizes() &&
                cut.equal(expected),
            message);
  };
  expect_rows(verify.request_slots, draft.request_slots, "request slots");
  expect_rows(verify.positions_causal, draft.positions_causal, "positions");
  expect_rows(verify.seq_lens_causal, draft.seq_lens_causal, "seq lens");
  expect_rows(verify.raw_out_loc, draft.raw_out_loc, "raw out loc");
  expect_rows(verify.page_table, draft.page_table, "page table");
  expect_rows(verify.swa_out_cache_loc, draft.swa_out_cache_loc,
              "SWA out loc");
  expect_rows(verify.swa_page_indices, draft.swa_page_indices,
              "SWA page indices");
  expect_rows(verify.swa_topk_lengths, draft.swa_topk_lengths, "SWA lengths");
  // Row k of request r is position prefix_r + k for k < gamma: the anchor
  // row stays at column 0 and the window's last (verify-only) row is gone.
  at::Tensor positions = draft.positions_causal.view({kBatch, kGamma});
  for (std::int64_t request = 0; request < kBatch; ++request) {
    const std::int64_t prefix = request * 100 + 7;
    for (std::int64_t row = 0; row < kGamma; ++row) {
      require(positions[request][row].item<std::int64_t>() == prefix + row,
              "draft row positions must be prefix + row");
    }
  }
  require(!draft.c4_paged_mqa_metadata.defined() &&
              !draft.c1_flashmla_num_splits.defined(),
          "draft metadata must start without a per-forward schedule");
  bool rejected = false;
  try {
    (void)qvac_grid::dspark_draft_query_metadata(verify, kGamma + 2);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  require(rejected, "query rows beyond the verify window must be rejected");
}

}  // namespace

int main() {
  try {
    at::Tensor candidates = at::tensor(
        {1, 2, 3, 4}, at::TensorOptions().dtype(at::kLong));
    auto full = qvac_grid::dspark_accept_greedy(
        candidates, logits({1, 2, 3, 4, 5}));
    require(full.accepted_draft_tokens == 4 && full.commit_length == 5 &&
            full.bonus_token == 5 && full.output_tokens.numel() == 5,
            "full acceptance mismatch");
    auto partial = qvac_grid::dspark_accept_greedy(
        candidates, logits({1, 2, 7, 4, 5}));
    require(partial.accepted_draft_tokens == 2 &&
            partial.commit_length == 3 && partial.bonus_token == 7,
            "partial acceptance mismatch");
    auto zero = qvac_grid::dspark_accept_greedy(
        candidates, logits({6, 2, 3, 4, 5}));
    require(zero.accepted_draft_tokens == 0 && zero.commit_length == 1 &&
            zero.bonus_token == 6,
            "zero acceptance mismatch");
    auto capped = qvac_grid::dspark_accept_greedy(
        candidates, logits({1, 2, 3, 4, 5}), 2);
    require(capped.commit_length == 2, "commit cap mismatch");

    at::Tensor target = logits({1, 2, 7, 4, 5});
    at::Tensor draft = logits({1, 2, 3, 4});
    at::Tensor uniforms = at::tensor(
        {0.0, 0.0, 0.99, 0.0, 0.5},
        at::TensorOptions().dtype(at::kDouble));
    auto sampled = qvac_grid::dspark_accept_sampling(
        candidates, target, draft, 1.0, uniforms);
    require(sampled.accepted_draft_tokens == 2 &&
            sampled.commit_length == 3 && sampled.bonus_token == 7 &&
            sampled.output_tokens.equal(
                at::tensor({1, 2, 7},
                           at::TensorOptions().dtype(at::kLong))),
            "sampling rejection mismatch");
    check_draft_query_metadata();
    std::cout << "component=deepseek_v4_dspark\n"
              << "full_accept=4\npartial_accept=2\nzero_accept=0\n"
              << "sampling_accept=2\n"
              << "draft_query_metadata=ok\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "deepseek_v4_dspark_smoke: FAIL: " << error.what() << '\n';
    return 1;
  }
}
