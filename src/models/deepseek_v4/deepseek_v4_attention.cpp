#include "qvac_grid/models/deepseek_v4/deepseek_v4_attention.h"
#include "qvac_grid/layers/norm/rms_norm.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_attn_backend.h"
#include "qvac_grid/model_executor/forward_context.h"
#include "qvac_grid/layers/radix_attention.h"
#include "qvac_grid/model_executor/debug_tensor_dump.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_cache_layout.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_stream_pool.h"
#include "qvac_grid/layers/quantization/fp8.h"
#include "qvac_grid/layers/rotary_embedding.h"
#include "qvac_grid/layers/attention/mqa_logits_utils.h"
#include "qvac_grid/model_executor/multi_device_cuda_graph.h"
#include "qvac_grid/model_executor/breakable_cuda_graph.h"

#include <c10/cuda/CUDAGuard.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <initializer_list>
#include <iostream>
#include <memory>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace qvac_grid {

namespace {

// Query-row cap for one packaged FlashMLA sparse-prefill launch.  This is the
// kernel-side bound on the rows submitted per call (the planner's 16K cap),
// not the scheduler's chunked-prefill budget: a scheduler chunk larger than
// this is split into several launches over the same packed KV.
constexpr std::int64_t kSparsePrefillQueryChunk = 16384;

at::Tensor build_freqs(const DeepseekV4ModelConfig &config,
                       std::int64_t layer_id, const at::Device &device) {
  const bool compressed = config.compress_ratios.at(layer_id) != 0;
  const double base =
      compressed ? config.compress_rope_theta : config.rope_theta;
  // YaRN applies only on compressed layers, with factor/beta_fast/beta_slow
  // and original_max_position_embeddings taken from config.json rope_scaling
  // (original_seq_len is 0, i.e. no YaRN, for pure SWA layers).
  const double factor = config.rope_scaling_factor;
  const double beta_fast = config.rope_scaling_beta_fast;
  const double beta_slow = config.rope_scaling_beta_slow;
  const std::int64_t original_length =
      compressed ? config.rope_scaling_original_max_position_embeddings : 0;
  if (compressed && original_length <= 0) {
    throw std::runtime_error(
        "DeepSeek V4 compressed layers require rope_scaling."
        "original_max_position_embeddings in config.json");
  }
  auto scaling = config.rope_scaling.is_null()
      ? json::Value::Object{} : config.rope_scaling.object();
  scaling["rope_type"] = json::Value(std::string("complex"));
  scaling["factor"] = json::Value(factor);
  scaling["beta_fast"] = json::Value(beta_fast);
  scaling["beta_slow"] = json::Value(beta_slow);
  scaling["original_max_position_embeddings"] = json::Value(original_length);
  return get_rope({.head_size = config.qk_rope_head_dim,
      .rotary_dim = config.qk_rope_head_dim,
      .max_position = config.max_position_embeddings,
      .base = base,
      .is_neox_style = false,
      .rope_scaling = json::Value(std::move(scaling)),
      .device = device})->cos_sin_cache;
}

} // namespace

void DSV4AttnMetadata::copy_(const DSV4AttnMetadata &other) {
  if (page_size != other.page_size || batch_size != other.batch_size ||
      block_size != other.block_size || graph_bucket != other.graph_bucket ||
      forward_mode != other.forward_mode ||
      (forward_mode != ForwardMode::DECODE &&
       (c4_phase != other.c4_phase ||
        c128_graph_regime != other.c128_graph_regime))) {
    throw std::invalid_argument("incompatible DSV4 graph metadata");
  }
  const auto copy = [](at::Tensor &target, const at::Tensor &source,
                       const char *name) {
    if (!target.defined() || !source.defined() ||
        target.sizes() != source.sizes() ||
        target.scalar_type() != source.scalar_type()) {
      throw std::invalid_argument(std::string("incompatible DSV4 metadata: ") +
                                  name);
    }
    target.copy_(source, true);
  };
  copy(prefix_lens, other.prefix_lens, "prefix lengths");
  copy(request_slots, other.request_slots, "request slots");
  copy(positions_causal, other.positions_causal, "positions");
  copy(seq_lens_causal, other.seq_lens_causal, "sequence lengths");
  copy(raw_out_loc, other.raw_out_loc, "raw output locations");
  copy(page_table, other.page_table, "page table");
  copy(swa_out_cache_loc, other.swa_out_cache_loc, "SWA output locations");
  copy(swa_page_indices, other.swa_page_indices, "SWA page indices");
  copy(swa_topk_lengths, other.swa_topk_lengths, "SWA lengths");
  copy(c4_out_loc, other.c4_out_loc, "C4 output locations");
  copy(c4_positions, other.c4_positions, "C4 positions");
  copy(c4_topk_lengths_raw, other.c4_topk_lengths_raw, "C4 raw lengths");
  copy(c4_topk_lengths_clamp1, other.c4_topk_lengths_clamp1,
       "C4 clamped lengths");
  copy(c4_sparse_topk_lengths, other.c4_sparse_topk_lengths,
       "C4 sparse lengths");
  copy(c4_boundary_rows, other.c4_boundary_rows, "C4 boundary rows");
  copy(c4_boundary_slots, other.c4_boundary_slots, "C4 boundary slots");
  copy(c4_boundary_locations, other.c4_boundary_locations,
       "C4 boundary locations");
  copy(c128_out_loc, other.c128_out_loc, "C128 output locations");
  copy(c128_positions, other.c128_positions, "C128 positions");
  copy(c128_topk_lengths_raw, other.c128_topk_lengths_raw, "C128 raw lengths");
  copy(c128_page_indices, other.c128_page_indices, "C128 page indices");
  copy(c128_topk_lengths_clamp1, other.c128_topk_lengths_clamp1,
       "C128 lengths");
}

namespace {

// Debug cross-check for QVAC_GRID_DEEPSEEK_VERIFY_TOPK_V2.  The v1 kernel
// returns request-local raw indices (its dst_raw_indices output) while v2
// returns page-table-mapped indices, so the v1 result is mapped through the
// page table before comparing the selected sets.
// Ordering differs between the kernels; the sets must not.
void verify_topk_v2_against_v1(DeepseekAotOps &ops, const at::Tensor &score,
                               const at::Tensor &key_end,
                               const at::Tensor &page_table,
                               const at::Tensor &v2_indices,
                               std::int64_t page_size) {
  at::Tensor raw = ops.topk_transform_c4(score, key_end, page_table, page_size);
  at::Tensor valid = raw.ge(0);
  at::Tensor clamped = raw.clamp_min(0);
  at::Tensor page_slot = at::floor_divide(clamped, page_size)
                             .clamp_max(page_table.size(1) - 1)
                             .to(at::kLong);
  at::Tensor physical = page_table.gather(1, page_slot) * page_size +
                        at::remainder(clamped, page_size);
  at::Tensor v1_pages =
      at::where(valid, physical.to(at::kInt), at::full_like(raw, -1));
  at::Tensor v1_sorted = std::get<0>(v1_pages.sort(1));
  at::Tensor v2_sorted = std::get<0>(v2_indices.sort(1));
  if (v1_sorted.sizes() != v2_sorted.sizes() ||
      !at::equal(v1_sorted, v2_sorted)) {
    const std::int64_t v1_count = valid.sum().item<std::int64_t>();
    const std::int64_t v2_count = v2_indices.ge(0).sum().item<std::int64_t>();
    throw std::runtime_error(
        "DeepSeek Top-K v2 selection differs from v1 (v1 valid=" +
        std::to_string(v1_count) + ", v2 valid=" + std::to_string(v2_count) +
        ", key_end=" + std::to_string(key_end.item<std::int64_t>()) + ")");
  }
}

// SGLANG_OPT_DSV4_NONPAGED_INDEXER (default on) and
// SGLANG_OPT_DSV4_NONPAGED_INDEXER_MIN_QUERY_TOKENS (default 8192) gate the
// contiguous-key prefill indexer.
bool nonpaged_indexer_enabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("SGLANG_OPT_DSV4_NONPAGED_INDEXER");
    return value == nullptr || *value == '\0' || std::string(value) != "0";
  }();
  return enabled;
}

std::int64_t nonpaged_indexer_min_query_tokens() {
  static const std::int64_t threshold = [] {
    const char *value =
        std::getenv("SGLANG_OPT_DSV4_NONPAGED_INDEXER_MIN_QUERY_TOKENS");
    if (value == nullptr || *value == '\0')
      return std::int64_t{8192};
    const long long parsed = std::stoll(value);
    if (parsed < 0) {
      throw std::runtime_error(
          "invalid SGLANG_OPT_DSV4_NONPAGED_INDEXER_MIN_QUERY_TOKENS");
    }
    return static_cast<std::int64_t>(parsed);
  }();
  return threshold;
}

// Debug cross-check for QVAC_GRID_DEEPSEEK_VERIFY_PAGED_INDEXER.  Both prefill
// indexer paths feed the same v1 Top-K transform with request-local raw
// indices, so the selected sets normally agree and only their order differs.
// The two DeepGEMM logits kernels (fp8_mqa_logits and fp8_paged_mqa_logits)
// accumulate in different orders, so a Top-K boundary flip is legitimate
// when the score margin between the swapped keys is within the kernels'
// own logits discrepancy on that row; such rows are reported as warnings.
// Any other difference is a bug and aborts the forward.
void verify_prefill_indexer_selection(const at::Tensor &selected,
                                      const at::Tensor &selected_score,
                                      const at::Tensor &reference,
                                      const at::Tensor &reference_score,
                                      bool selected_nonpaged,
                                      const at::Tensor &key_end) {
  at::Tensor selected_sorted = std::get<0>(selected.sort(1));
  at::Tensor reference_sorted = std::get<0>(reference.sort(1));
  if (selected_sorted.sizes() == reference_sorted.sizes() &&
      at::equal(selected_sorted, reference_sorted)) {
    return;
  }
  const std::string paths = std::string("DeepSeek prefill ") +
                            (selected_nonpaged ? "non-paged" : "paged") +
                            " indexer Top-K differs from the " +
                            (selected_nonpaged ? "paged" : "non-paged") +
                            " path";
  if (selected_sorted.sizes() != reference_sorted.sizes()) {
    throw std::runtime_error(paths + " (shape mismatch)");
  }
  at::Tensor rows =
      selected_sorted.ne(reference_sorted).any(1).nonzero().flatten();
  const std::int64_t first = rows.select(0, 0).item<std::int64_t>();
  const std::int64_t width =
      std::min(selected_score.size(1), reference_score.size(1));
  at::Tensor sel_score =
      selected_score.index_select(0, rows).narrow(1, 0, width).to(at::kFloat);
  at::Tensor ref_score =
      reference_score.index_select(0, rows).narrow(1, 0, width).to(at::kFloat);
  at::Tensor row_key_end = key_end.index_select(0, rows).to(at::kLong);
  at::Tensor valid = at::arange(width, row_key_end.options())
                         .unsqueeze(0)
                         .lt(row_key_end.unsqueeze(1));
  const auto membership = [&](const at::Tensor &indices) {
    at::Tensor picks = indices.index_select(0, rows);
    at::Tensor mask =
        at::zeros({rows.numel(), width}, picks.options().dtype(at::kInt));
    mask.scatter_(1, picks.clamp(0, width - 1).to(at::kLong),
                  picks.ge(0).to(at::kInt));
    return mask.gt(0).logical_and(valid);
  };
  at::Tensor only_selected =
      membership(selected).logical_and(membership(reference).logical_not());
  at::Tensor only_reference =
      membership(reference).logical_and(membership(selected).logical_not());
  const float inf = std::numeric_limits<float>::infinity();
  // Each path's own scores rank its picks above the other path's picks; the
  // margin is how far apart the swapped keys are under that path's kernel.
  at::Tensor margin_selected =
      sel_score.masked_fill(only_selected.logical_not(), inf).amin(1) -
      sel_score.masked_fill(only_reference.logical_not(), -inf).amax(1);
  at::Tensor margin_reference =
      ref_score.masked_fill(only_reference.logical_not(), inf).amin(1) -
      ref_score.masked_fill(only_selected.logical_not(), -inf).amax(1);
  at::Tensor kernel_gap =
      (sel_score - ref_score).abs().masked_fill(valid.logical_not(), 0).amax(1);
  at::Tensor tolerance = kernel_gap * 2 + 1e-6;
  const bool explained = margin_selected.le(tolerance)
                             .logical_and(margin_reference.le(tolerance))
                             .all()
                             .item<bool>();
  const std::string detail =
      std::to_string(rows.numel()) + " of " + std::to_string(selected.size(0)) +
      " rows differ; first row " + std::to_string(first) + " has key_end " +
      std::to_string(key_end.select(0, first).item<std::int64_t>()) +
      "; max score margin " +
      std::to_string(std::max(margin_selected.max().item<float>(),
                              margin_reference.max().item<float>())) +
      " vs max kernel logits gap " +
      std::to_string(kernel_gap.max().item<float>());
  if (!explained) {
    throw std::runtime_error(paths + " (" + detail + ")");
  }
  std::cerr << "warning: " << paths << " only at near-tied keys (" << detail
            << ")" << std::endl;
}

} // namespace

DSV4AttnMetadata make_dsv4_attn_metadata(
    const DeepseekV4ModelConfig &config, const DeepseekV4TokenToKvPool &cache,
    const DeepseekV4RequestAllocation &request, std::int64_t prefix_length,
    std::int64_t query_tokens, std::int64_t graph_bucket) {
  if (!cache.active(request) || prefix_length < 1 || query_tokens < 1 ||
      graph_bucket < query_tokens ||
      cache.reserved_length(request) < prefix_length + query_tokens) {
    throw std::invalid_argument("invalid DSV4 attention metadata request");
  }
  const at::Device device = cache.storage().swa_buffer(0).device();
  const auto i32 = at::TensorOptions().device(device).dtype(at::kInt);
  const auto i64 = at::TensorOptions().device(device).dtype(at::kLong);
  const std::int64_t swa_width = ((config.sliding_window + 127) / 128) * 128;
  const std::int64_t slot = request.request.slot;
  const std::int64_t max_c128 = (cache.max_context_length() + 127) / 128;
  const std::int64_t c128_width =
      std::max<std::int64_t>(128, ((max_c128 + 127) / 128) * 128);
  const std::int64_t max_pages = cache.max_pages();
  // Shapes only. refresh_dsv4_attn_metadata fills the rows with the device
  // plan kernels (block lengths, causal SWA indices, compressed metadata).
  at::Tensor positions = at::empty({graph_bucket}, i32);
  at::Tensor sequence_lengths = at::empty({graph_bucket}, i32);
  at::Tensor c4_raw = at::empty({graph_bucket}, i32);
  at::Tensor c4_clamp = at::empty({graph_bucket}, i32);
  at::Tensor c128_raw = at::empty({graph_bucket}, i32);
  at::Tensor c128_clamp = at::empty({graph_bucket}, i32);
  const at::Tensor empty_i64 = at::empty({0}, i64);
  return {
      .page_size = 256,
      .batch_size = 1,
      .block_size = query_tokens,
      .graph_bucket = graph_bucket,
      .c4_phase = prefix_length % 4,
      .c128_graph_regime = prefix_length + query_tokens < 128
                               ? 0
                               : (prefix_length >= 128 ? 1 : -1),
      .prefix_lens = at::full({1}, prefix_length, i64),
      .request_slots = at::full({graph_bucket}, slot, i64),
      .positions_causal = std::move(positions),
      .seq_lens_causal = std::move(sequence_lengths),
      .raw_out_loc = at::empty({graph_bucket}, i64),
      .page_table = at::zeros({graph_bucket, max_pages}, i32),
      .swa_out_cache_loc = at::empty({graph_bucket}, i32),
      .swa_page_indices = at::full({graph_bucket, 1, swa_width}, -1, i32),
      .swa_topk_lengths = at::empty({graph_bucket}, i32),
      .c4_out_loc = at::empty({graph_bucket}, i64),
      .c4_positions = at::empty({graph_bucket}, i32),
      .c4_topk_lengths_raw = std::move(c4_raw),
      .c4_topk_lengths_clamp1 = std::move(c4_clamp),
      .c4_sparse_topk_lengths = at::empty({graph_bucket}, i32),
      .c4_boundary_rows = empty_i64,
      .c4_boundary_slots = empty_i64.clone(),
      .c4_boundary_locations = empty_i64.clone(),
      .c128_out_loc = at::empty({graph_bucket}, i64),
      .c128_positions = at::empty({graph_bucket}, i32),
      .c128_topk_lengths_raw = std::move(c128_raw),
      .c128_page_indices = at::full({graph_bucket, 1, c128_width}, -1, i32),
      .c128_topk_lengths_clamp1 = std::move(c128_clamp),
  };
}

DSV4AttnMetadata make_dsv4_attn_metadata_batch(
    const DeepseekV4ModelConfig &config, const DeepseekV4TokenToKvPool &cache,
    const std::vector<DeepseekV4RequestAllocation> &requests,
    const std::vector<std::int64_t> &prefix_lengths, std::int64_t block_size) {
  if (requests.empty() || requests.size() != prefix_lengths.size() ||
      requests.size() > 256 || block_size <= 0) {
    throw std::invalid_argument("invalid DSV4 metadata batch");
  }
  std::vector<DSV4AttnMetadata> rows;
  rows.reserve(requests.size());
  for (std::size_t index = 0; index < requests.size(); ++index) {
    rows.push_back(make_dsv4_attn_metadata(config, cache, requests[index],
                                           prefix_lengths[index], block_size,
                                           block_size));
  }
  const auto concatenate = [&](auto member) {
    std::vector<at::Tensor> tensors;
    tensors.reserve(rows.size());
    for (const auto &row : rows)
      tensors.push_back(row.*member);
    return at::cat(tensors, 0).contiguous();
  };
  const bool same_phase = std::all_of(
      prefix_lengths.begin(), prefix_lengths.end(), [&](std::int64_t value) {
        return value % 4 == prefix_lengths.front() % 4;
      });
  const bool short_c128 = std::all_of(
      prefix_lengths.begin(), prefix_lengths.end(),
      [&](std::int64_t prefix) { return prefix + block_size < 128; });
  const bool long_c128 =
      std::all_of(prefix_lengths.begin(), prefix_lengths.end(),
                  [](std::int64_t prefix) { return prefix >= 128; });
  const at::Tensor empty_i64 =
      at::empty({0}, rows.front().positions_causal.options().dtype(at::kLong));
  return {
      .page_size = rows.front().page_size,
      .batch_size = static_cast<std::int64_t>(rows.size()),
      .block_size = block_size,
      .graph_bucket = static_cast<std::int64_t>(rows.size()) * block_size,
      .c4_phase = same_phase ? prefix_lengths.front() % 4 : -1,
      .c128_graph_regime = short_c128 ? 0 : (long_c128 ? 1 : -1),
      .prefix_lens = concatenate(&DSV4AttnMetadata::prefix_lens),
      .request_slots = concatenate(&DSV4AttnMetadata::request_slots),
      .positions_causal = concatenate(&DSV4AttnMetadata::positions_causal),
      .seq_lens_causal = concatenate(&DSV4AttnMetadata::seq_lens_causal),
      .raw_out_loc = concatenate(&DSV4AttnMetadata::raw_out_loc),
      .page_table = concatenate(&DSV4AttnMetadata::page_table),
      .swa_out_cache_loc = concatenate(&DSV4AttnMetadata::swa_out_cache_loc),
      .swa_page_indices = concatenate(&DSV4AttnMetadata::swa_page_indices),
      .swa_topk_lengths = concatenate(&DSV4AttnMetadata::swa_topk_lengths),
      .c4_out_loc = concatenate(&DSV4AttnMetadata::c4_out_loc),
      .c4_positions = concatenate(&DSV4AttnMetadata::c4_positions),
      .c4_topk_lengths_raw =
          concatenate(&DSV4AttnMetadata::c4_topk_lengths_raw),
      .c4_topk_lengths_clamp1 =
          concatenate(&DSV4AttnMetadata::c4_topk_lengths_clamp1),
      .c4_sparse_topk_lengths =
          concatenate(&DSV4AttnMetadata::c4_sparse_topk_lengths),
      // Boundary rows are not consumed by the executable attention backend;
      // the raw metadata kernels encode the same transitions in the
      // output-location tensors. Keep these graph-stable for mixed phases.
      .c4_boundary_rows = empty_i64,
      .c4_boundary_slots = empty_i64.clone(),
      .c4_boundary_locations = empty_i64.clone(),
      .c128_out_loc = concatenate(&DSV4AttnMetadata::c128_out_loc),
      .c128_positions = concatenate(&DSV4AttnMetadata::c128_positions),
      .c128_topk_lengths_raw =
          concatenate(&DSV4AttnMetadata::c128_topk_lengths_raw),
      .c128_page_indices = concatenate(&DSV4AttnMetadata::c128_page_indices),
      .c128_topk_lengths_clamp1 =
          concatenate(&DSV4AttnMetadata::c128_topk_lengths_clamp1),
  };
}

DSV4AttnMetadata make_dsv4_attn_metadata_slots(
    const DeepseekV4ModelConfig &config, const DeepseekV4TokenToKvPool &cache,
    const at::Tensor &request_slots, const at::Tensor &prefix_lengths,
    std::int64_t block_size) {
  const std::int64_t batch = request_slots.numel();
  if (batch <= 0 || batch > 256 || block_size <= 0 ||
      prefix_lengths.numel() != batch || !request_slots.is_cuda() ||
      prefix_lengths.device() != request_slots.device()) {
    throw std::invalid_argument("invalid DSV4 slot metadata batch");
  }
  const auto i32 = request_slots.options().dtype(at::kInt);
  const auto i64 = request_slots.options().dtype(at::kLong);
  const std::int64_t rows = batch * block_size;
  const std::int64_t swa_width = ((config.sliding_window + 127) / 128) * 128;
  const std::int64_t max_c128 = (cache.max_context_length() + 127) / 128;
  const std::int64_t c128_width =
      std::max<std::int64_t>(128, ((max_c128 + 127) / 128) * 128);
  const at::Tensor empty_i64 = at::empty({0}, i64);
  return {
      .page_size = 256,
      .batch_size = batch,
      .block_size = block_size,
      .graph_bucket = rows,
      .c4_phase = -1,
      .c128_graph_regime = -1,
      .prefix_lens = prefix_lengths.to(at::kLong).contiguous(),
      // expand, not repeat_interleave: no host synchronization in capture.
      .request_slots = request_slots.to(at::kLong)
                           .view({batch, 1})
                           .expand({batch, block_size})
                           .reshape({rows})
                           .contiguous(),
      .positions_causal = at::empty({rows}, i32),
      .seq_lens_causal = at::empty({rows}, i32),
      .raw_out_loc = at::empty({rows}, i64),
      .page_table = at::zeros({rows, cache.max_pages()}, i32),
      .swa_out_cache_loc = at::empty({rows}, i32),
      .swa_page_indices = at::full({rows, 1, swa_width}, -1, i32),
      .swa_topk_lengths = at::empty({rows}, i32),
      .c4_out_loc = at::empty({rows}, i64),
      .c4_positions = at::empty({rows}, i32),
      .c4_topk_lengths_raw = at::empty({rows}, i32),
      .c4_topk_lengths_clamp1 = at::empty({rows}, i32),
      .c4_sparse_topk_lengths = at::empty({rows}, i32),
      .c4_boundary_rows = empty_i64,
      .c4_boundary_slots = empty_i64.clone(),
      .c4_boundary_locations = empty_i64.clone(),
      .c128_out_loc = at::empty({rows}, i64),
      .c128_positions = at::empty({rows}, i32),
      .c128_topk_lengths_raw = at::empty({rows}, i32),
      .c128_page_indices = at::full({rows, 1, c128_width}, -1, i32),
      .c128_topk_lengths_clamp1 = at::empty({rows}, i32),
  };
}

DeepseekV4MqaAttention::DeepseekV4MqaAttention(
    DeepseekV4Weights &weights, const DeepseekV4ModelConfig &config,
    DeepseekAotOps &ops, DeepGemmAot &deep_gemm, FlashMlaAot &flash_mla,
    std::int64_t layer_id, std::int64_t tensor_parallel_rank,
    std::int64_t tensor_parallel_size, at::Tensor shared_freqs)
    : DeepseekV4MqaAttention(
          weights, config, ops, deep_gemm, flash_mla,
          "model.layers." + std::to_string(layer_id) + ".self_attn", layer_id,
          tensor_parallel_rank, tensor_parallel_size, false,
          std::move(shared_freqs)) {}

DeepseekV4MqaAttention::DeepseekV4MqaAttention(
    DeepseekV4Weights &weights, const DeepseekV4ModelConfig &config,
    DeepseekAotOps &ops, DeepGemmAot &deep_gemm, FlashMlaAot &flash_mla,
    std::string prefix, std::int64_t cache_layer_id,
    std::int64_t tensor_parallel_rank, std::int64_t tensor_parallel_size,
    bool dspark_cache, at::Tensor shared_freqs)
    : config_(&config), ops_(&ops), deep_gemm_(&deep_gemm),
      flash_mla_(&flash_mla), layer_id_(cache_layer_id) {
  config.validate_tensor_parallel(tensor_parallel_size);
  if (weights.tensor_parallel_rank() != tensor_parallel_rank ||
      weights.tensor_parallel_size() != tensor_parallel_size) {
    throw std::invalid_argument(
        "DeepSeek MQA TP rank differs from the loaded weights' partition");
  }
  if (cache_layer_id < 0 ||
      (!dspark_cache && cache_layer_id >= config.num_hidden_layers) ||
      (dspark_cache &&
       cache_layer_id >=
           static_cast<std::int64_t>(config.dspark_target_layer_ids.size())) ||
      tensor_parallel_rank < 0 ||
      tensor_parallel_rank >= tensor_parallel_size) {
    throw std::invalid_argument("invalid DeepSeek MQA topology");
  }
  layer_id_ = cache_layer_id;
  dspark_cache_ = dspark_cache;
  // Heads, groups and the sink partition over attention TP (the parent TP
  // without attention DP): n_local_heads = n_heads / attn_tp_size.
  const std::int64_t attention_rank = weights.attention_tp_rank();
  local_heads_ = config.num_attention_heads / weights.attention_tp_size();
  // The attention projections on the shared parallel linears.
  const PackageKernels &kernels = deep_gemm.kernels();
  const auto options = [&](const std::string &name, bool quantized = true,
                           bool attention_tp = false) {
    return deepseek_v4_linear_options(weights, kernels, prefix + "." + name,
                                      quantized, attention_tp);
  };
  // One fused wqkv_a whose rows are wq_a's then wkv's, as load_weights
  // concatenates them. A DSpark draft layer keeps wkv as its own layer for
  // the target-hidden KV injection and CommitKvProj, so its sources stay
  // loaded until wkv takes them.
  wqkv_a_ = std::make_unique<ReplicatedLinear>(
      config.hidden_size, config.q_lora_rank + config.head_dim,
      options("wqkv_a"));
  deepseek_v4_load_linear(*wqkv_a_, weights, {prefix + ".wq_a", prefix + ".wkv"},
                          /*keep_sources=*/dspark_cache);
  if (dspark_cache) {
    wkv_ = std::make_unique<ReplicatedLinear>(config.hidden_size,
                                              config.head_dim, options("wkv"));
    deepseek_v4_load_linear(*wkv_, weights, {prefix + ".wkv"});
    for (const char *name : {".wq_a.weight", ".wq_a.weight_scale_inv"}) {
      if (weights.contains(prefix + name))
        (void)weights.take_tensor(prefix + name);
    }
  }
  wq_b_ = std::make_unique<ColumnParallelLinear>(
      config.q_lora_rank, config.num_attention_heads * config.head_dim,
      options("wq_b", true, true));
  deepseek_v4_load_linear(*wq_b_, weights, {prefix + ".wq_b"});
  wo_b_ = std::make_unique<RowParallelLinear>(
      config.o_groups * config.o_lora_rank, config.hidden_size,
      options("wo_b", true, true), /*input_is_parallel=*/true, /*reduce_results=*/false);
  deepseek_v4_load_linear(*wo_b_, weights, {prefix + ".wo_b"});
  q_norm_weight_ = &weights.tensor(prefix + ".q_norm.weight");
  kv_norm_weight_ = &weights.tensor(prefix + ".kv_norm.weight");
  wo_a_weight_ = &weights.tensor(prefix + ".wo_a.weight");
  if (wo_a_weight_->scalar_type() == at::kFloat8_e4m3fn) {
    wo_a_scale_ = &weights.tensor(prefix + ".wo_a.weight_scale_inv");
  }
  compress_ratio_ =
      dspark_cache ? 0 : config.compress_ratios.at(cache_layer_id);
  if (compress_ratio_ != 0) {
    compressor_wkv_gate_ =
        weights.tensor(prefix + ".compressor.wkv_gate.weight")
            .to(at::kBFloat16)
            .contiguous();
    at::Tensor raw_ape =
        weights.tensor(prefix + ".compressor.ape").to(at::kFloat);
    if (compress_ratio_ == 4) {
      const auto halves = raw_ape.chunk(2, -1);
      compressor_ape_ =
          at::cat({halves[0], halves[1]}, 0).view({8, 512}).contiguous();
    } else {
      compressor_ape_ = raw_ape.view({128, 512}).contiguous();
    }
    compressor_norm_weight_ = weights.tensor(prefix + ".compressor.norm.weight")
                                  .to(at::kFloat)
                                  .contiguous();
    if (compress_ratio_ == 4) {
      indexer_wq_b_ = std::make_unique<ReplicatedLinear>(
          config.q_lora_rank, config.index_n_heads * config.index_head_dim,
          options("indexer.wq_b"));
      deepseek_v4_load_linear(*indexer_wq_b_, weights,
                              {prefix + ".indexer.wq_b"});
      // weights_proj takes no quant_config (expert_pack only).
      indexer_weights_proj_ = std::make_unique<ReplicatedLinear>(
          config.hidden_size, config.index_n_heads,
          options("indexer.weights_proj", /*quantized=*/false));
      deepseek_v4_load_linear(*indexer_weights_proj_, weights,
                              {prefix + ".indexer.weights_proj"});
      indexer_compressor_wkv_gate_ =
          weights.tensor(prefix + ".indexer.compressor.wkv_gate.weight")
              .to(at::kBFloat16)
              .contiguous();
      at::Tensor index_raw_ape =
          weights.tensor(prefix + ".indexer.compressor.ape").to(at::kFloat);
      const auto index_halves = index_raw_ape.chunk(2, -1);
      indexer_compressor_ape_ = at::cat({index_halves[0], index_halves[1]}, 0)
                                    .view({8, 128})
                                    .contiguous();
      indexer_compressor_norm_weight_ =
          weights.tensor(prefix + ".indexer.compressor.norm.weight")
              .to(at::kFloat)
              .contiguous();
    }
  }
  const at::Tensor &sink = weights.tensor(prefix + ".attn_sink");
  attention_sink_ =
      sink.narrow(0, attention_rank * local_heads_, local_heads_)
          .to(at::kFloat)
          .contiguous();
  attention_sink_padded_ = at::zeros({64}, attention_sink_.options());
  attention_sink_padded_.narrow(0, 0, local_heads_).copy_(attention_sink_);
  if (wq_b_->output_size_per_partition != local_heads_ * config.head_dim ||
      q_norm_weight_->numel() != config.q_lora_rank ||
      kv_norm_weight_->numel() != config.head_dim) {
    throw std::runtime_error("invalid DeepSeek MQA checkpoint ABI");
  }
  freqs_real_ = shared_freqs.defined()
                    ? std::move(shared_freqs)
                    : build_freqs(config, dspark_cache ? 0 : cache_layer_id,
                                  q_norm_weight_->device());
  if (!freqs_real_.is_cuda() || freqs_real_.scalar_type() != at::kFloat ||
      !freqs_real_.is_contiguous() ||
      freqs_real_.sizes() != at::IntArrayRef({config.max_position_embeddings,
                                              config.qk_rope_head_dim})) {
    throw std::runtime_error("invalid shared DeepSeek RoPE table");
  }
  device_index_ = q_norm_weight_->get_device();
  check_deepseek_cuda(cudaSetDevice(device_index_),
                      "cudaSetDevice(DeepSeek attention streams)");
  for (cudaEvent_t *event : {&multi_stream_ready_, &qkv_a_ready_, &q_lora_ready_,
                             &indexer_ready_, &indexer_weights_ready_,
                             &indexer_query_done_, &kv_done_,
                             &compressor_done_, &indexer_done_}) {
    check_deepseek_cuda(cudaEventCreateWithFlags(event, cudaEventDisableTiming),
                        "cudaEventCreate(DeepSeek attention overlap)");
  }
  // Target layers only: DSpark draft layers keep their own envelope
  // (dspark_stream_policy).
  const auto &files = kernels.manifest().data_files();
  if (!dspark_cache &&
      std::any_of(files.begin(), files.end(), [](const auto &file) {
        return file.name == "attention_stream_policy";
      })) {
    stream_policy_ = deepseek_v4_parse_attention_stream_policy(
        kernels.data("attention_stream_policy"));
  }
}

DeepseekV4AttentionStreamPolicy
deepseek_v4_parse_attention_stream_policy(const json::Value &policy) {
  if (policy.at("format_version").integer() != 1)
    throw std::invalid_argument(
        "unsupported DeepSeek attention_stream_policy format_version");
  DeepseekV4AttentionStreamPolicy parsed;
  parsed.target_verify_max_rows =
      policy.at("target_verify_max_rows").integer();
  // A package may widen the verify overlap, never narrow it below the
  // 64-row limit every other mode keeps.
  if (parsed.target_verify_max_rows < parsed.max_rows)
    throw std::invalid_argument(
        "DeepSeek attention_stream_policy target_verify_max_rows is below 64");
  return parsed;
}

const ReplicatedLinear &DeepseekV4MqaAttention::wkv() const {
  if (!wkv_)
    throw std::logic_error("DeepSeek MQA wkv is kept for DSpark draft layers only");
  return *wkv_;
}

DeepseekV4MqaAttention::~DeepseekV4MqaAttention() {
  if (device_index_ >= 0)
    cudaSetDevice(device_index_);
  for (cudaEvent_t event : {multi_stream_ready_, qkv_a_ready_, q_lora_ready_,
                            indexer_ready_, indexer_weights_ready_,
                            indexer_query_done_, kv_done_,
                            compressor_done_, indexer_done_}) {
    if (event != nullptr)
      cudaEventDestroy(event);
  }
}

at::Tensor
DeepseekV4MqaAttention::forward_prefill(const at::Tensor &input,
                                        const at::Tensor &positions) const {
  return forward_prefill_impl(input, positions, nullptr, nullptr, nullptr);
}

at::Tensor DeepseekV4MqaAttention::forward_prefill(
    const at::Tensor &input, const at::Tensor &positions,
    DeepseekV4TokenToKvPool &cache, const DeepseekV4RequestAllocation &request,
    const DSV4PrefillMetadata &metadata) const {
  return forward_prefill_impl(input, positions, &cache, &request, &metadata);
}

at::Tensor DeepseekV4MqaAttention::forward_prefill_graph(
    const at::Tensor &input, const at::Tensor &positions,
    const DeepseekV4PrefillGraphLive &live) const {
  // The bucket's rows: wqkv_a, q_norm, wq_b and the Q norm/RoPE into the
  // 64-head FlashMLA query, and the C4 indexer query, as prepare() and
  // prepare_indexer_query() run them for the eager forward.
  const DeepseekV4MqaPrepared prepared = prepare(input, positions, true, false);
  DeepseekIndexerQuery indexer;
  if (compress_ratio_ == 4)
    indexer = prepare_indexer_query(input, prepared.q_lora, positions);
  at::Tensor output = at::empty({input.size(0), local_heads_, config_->head_dim},
                                prepared.q.options());
  BreakableCudaGraph::Tensors bucket{input, prepared.q, prepared.q_lora,
                                     prepared.kv_raw, output};
  if (indexer.query_fp8.defined()) {
    bucket.push_back(indexer.query_fp8);
    bucket.push_back(indexer.weights);
  }
  // An eager break around the attention backend: the callback writes
  // the live rows into the graph's output buffer and returns nothing.
  BreakableCudaGraph::eager(bucket, [this, &live](const BreakableCudaGraph::Tensors &in) {
    prefill_graph_attention(in, live);
    return BreakableCudaGraph::Tensors{};
  });
  return project_attention_output(output, positions);
}

void DeepseekV4MqaAttention::prefill_graph_attention(
    const std::vector<at::Tensor> &bucket,
    const DeepseekV4PrefillGraphLive &live) const {
  const std::int64_t n = live.tokens;
  if (!live.cache || (bucket.size() != 5 && bucket.size() != 7) || n <= 0 ||
      n > bucket[0].size(0) || live.positions.numel() != n ||
      live.rows.empty() == !(live.request && live.metadata))
    throw std::logic_error("DeepSeek prefill graph attention has no live rows");
  const auto rows = [n](const at::Tensor &tensor) { return tensor.narrow(0, 0, n); };
  const at::Tensor input = rows(bucket[0]);
  const DeepseekV4MqaPrepared prepared{
      .q_lora = rows(bucket[2]),
      .q = rows(bucket[1]),
      .kv_raw = rows(bucket[3]),
  };
  DeepseekIndexerQuery indexer;
  if (bucket.size() == 7) indexer = {.query_fp8 = rows(bucket[5]), .weights = rows(bucket[6])};
  const at::Tensor &output = bucket[4];
  at::Tensor local;
  if (live.rows.empty()) {
    // forward_prefill's single pooled request.
    (void)forward_prefill_impl(input, live.positions, live.cache, &*live.request,
                               &*live.metadata, nullptr, &prepared, true, nullptr,
                               indexer.query_fp8.defined() ? &indexer : nullptr, &local);
  } else {
    local = forward_mixed_attention(input, live.positions, *live.cache, live.rows,
                                    prepared, indexer);
  }
  output.narrow(0, 0, n).copy_(local);
  if (output.size(0) > n) output.narrow(0, n, output.size(0) - n).zero_();
}

namespace {

// Debug cross-checks that need the per-row reference path. Both paths give
// the same attention inputs, so the choice never changes results.
bool row_sparse_prefill_requested() {
  static const bool requested =
      std::getenv("QVAC_GRID_DEEPSEEK_ROW_SPARSE_PREFILL") != nullptr ||
      std::getenv("QVAC_GRID_DEEPSEEK_VERIFY_PACKED_SPARSE") != nullptr ||
      std::getenv("QVAC_GRID_DEEPSEEK_VERIFY_PAGED_INDEXER") != nullptr;
  return requested;
}

// Host int64 vectors to the device with one asynchronous pinned upload.
std::vector<at::Tensor>
upload_int64(std::initializer_list<const std::vector<std::int64_t> *> parts,
             const at::Device &device) {
  std::int64_t total = 0;
  for (const auto *part : parts) total += static_cast<std::int64_t>(part->size());
  at::Tensor host = at::empty({std::max<std::int64_t>(total, 1)},
                              at::TensorOptions().dtype(at::kLong).pinned_memory(true));
  std::int64_t *data = host.data_ptr<std::int64_t>();
  std::int64_t offset = 0;
  for (const auto *part : parts) {
    std::copy(part->begin(), part->end(), data + offset);
    offset += static_cast<std::int64_t>(part->size());
  }
  const at::Tensor device_values = host.to(device, /*non_blocking=*/true);
  std::vector<at::Tensor> result;
  offset = 0;
  for (const auto *part : parts) {
    const auto size = static_cast<std::int64_t>(part->size());
    result.push_back(device_values.narrow(0, offset, size));
    offset += size;
  }
  return result;
}

// req_to_token[slot, position] for parallel int64 slot/position tensors.
at::Tensor full_locations(const DeepseekV4TokenToKvPool &cache,
                          const at::Tensor &slots, const at::Tensor &positions) {
  const at::Tensor &table = cache.request_pool().req_to_token();
  if (table.dim() != 2 || !table.is_contiguous())
    throw std::logic_error("DeepSeek req_to_token must be a contiguous [slots, tokens] table");
  return table.view({-1})
      .index_select(0, slots * table.size(1) + positions)
      .to(at::kLong);
}

// Request layout, SWA ring rows and prefix tails of a multi-request EXTEND
// (rows are packed in batch order).
std::shared_ptr<DSV4BatchedSparsePrefill> build_batched_sparse_prefill(
    const DeepseekV4TokenToKvPool &cache,
    const std::vector<DeepseekV4MixedRow> &rows, const at::Tensor &positions,
    std::int64_t window) {
  const auto requests = static_cast<std::int64_t>(rows.size());
  const std::int64_t tokens = positions.size(0);
  std::vector<std::int64_t> query_start(requests + 1, 0), sequence(requests),
      gather(requests), swa_offsets(requests), row_requests, chunk_slots,
      tail_slots, tail_positions, tail_rows, chunk_rows;
  row_requests.reserve(tokens);
  chunk_slots.reserve(tokens);
  chunk_rows.reserve(tokens);
  std::int64_t swa = 0;
  for (std::int64_t r = 0; r < requests; ++r) {
    const auto &row = rows[r];
    const std::int64_t length = row.length;
    const std::int64_t sequence_length = cache.sequence_length(row.request);
    const std::int64_t prefix = sequence_length - length;
    if (row.offset != query_start[r] || length <= 0 || prefix < 0 ||
        row.offset + length > tokens || !cache.active(row.request))
      throw std::invalid_argument("invalid DeepSeek mixed attention row");
    const std::int64_t gather_length =
        std::min<std::int64_t>(sequence_length, length + window - 1);
    const std::int64_t tail = gather_length - length;
    const std::int64_t slot = row.request.request.slot;
    query_start[r + 1] = query_start[r] + length;
    sequence[r] = sequence_length;
    gather[r] = gather_length;
    swa_offsets[r] = swa;
    row_requests.insert(row_requests.end(), length, r);
    for (std::int64_t k = 0; k < tail; ++k) {
      tail_slots.push_back(slot);
      tail_positions.push_back(prefix - tail + k);
      tail_rows.push_back(swa + k);
    }
    for (std::int64_t j = 0; j < length; ++j) chunk_rows.push_back(swa + tail + j);
    chunk_slots.insert(chunk_slots.end(), length, slot);
    swa += gather_length;
  }
  if (query_start[requests] != tokens ||
      swa > std::numeric_limits<std::int32_t>::max())
    throw std::invalid_argument("invalid DeepSeek batched sparse prefill workspace extent");
  auto batch = std::make_shared<DSV4BatchedSparsePrefill>();
  batch->requests = requests;
  batch->tokens = tokens;
  batch->total_swa = swa;
  batch->total_tail = static_cast<std::int64_t>(tail_slots.size());
  auto device = upload_int64(
      {&query_start, &sequence, &gather, &swa_offsets, &row_requests,
       &chunk_slots, &tail_slots, &tail_positions, &tail_rows, &chunk_rows},
      positions.device());
  batch->query_start_loc = device[0].to(at::kInt);
  batch->sequence_lengths = device[1].to(at::kInt);
  batch->gather_lengths = device[2].to(at::kInt);
  batch->swa_offsets = device[3].to(at::kInt);
  batch->row_requests = device[4];
  batch->query_pos = positions.to(at::kInt).contiguous();
  const at::Tensor &full_to_swa = cache.full_to_swa_index_mapping();
  batch->chunk_locations =
      full_to_swa.index_select(0, full_locations(cache, device[5], positions))
          .to(at::kInt).contiguous();
  if (batch->total_tail != 0) {
    batch->tail_locations =
        full_to_swa.index_select(0, full_locations(cache, device[6], device[7]))
            .to(at::kInt).contiguous();
    batch->tail_rows = device[8];
    batch->chunk_rows = device[9];
  }
  return batch;
}

// Every request's live compressed history (seq_len / ratio rows), packed
// ahead of all SWA regions.
const DSV4BatchedCompressedGather &
ensure_batched_compressed(DSV4BatchedSparsePrefill &batch,
                          const DeepseekV4TokenToKvPool &cache,
                          const std::vector<DeepseekV4MixedRow> &rows,
                          const at::Tensor &positions, std::int64_t ratio) {
  auto found = batch.compressed.find(ratio);
  if (found != batch.compressed.end()) return found->second;
  std::vector<std::int64_t> slots, completed, compressed_base;
  compressed_base.reserve(rows.size());
  std::int64_t count = 0;
  std::int64_t max_per_request = 0;
  for (const auto &row : rows) {
    const std::int64_t compressed = cache.sequence_length(row.request) / ratio;
    const std::int64_t slot = row.request.request.slot;
    compressed_base.push_back(count);
    for (std::int64_t c = 0; c < compressed; ++c) {
      slots.push_back(slot);
      completed.push_back(c * ratio + ratio - 1);
    }
    count += compressed;
    max_per_request = std::max(max_per_request, compressed);
  }
  if (count > std::numeric_limits<std::int32_t>::max() - batch.total_swa)
    throw std::invalid_argument("DeepSeek batched sparse prefill workspace exceeds int32 indices");
  DSV4BatchedCompressedGather gather;
  gather.count = count;
  gather.max_per_request = max_per_request;
  auto device = upload_int64({&slots, &completed, &compressed_base}, positions.device());
  gather.compressed_base = device[2].to(at::kInt);
  gather.swa_base = (batch.swa_offsets + static_cast<std::int32_t>(count)).to(at::kInt);
  if (count != 0) {
    gather.flat_locations =
        at::floor_divide(full_locations(cache, device[0], device[1]), ratio)
            .to(at::kInt).contiguous();
  }
  return batch.compressed.emplace(ratio, std::move(gather)).first->second;
}

}  // namespace

at::Tensor DeepseekV4MqaAttention::forward_mixed(
    const at::Tensor &input, const at::Tensor &positions,
    DeepseekV4TokenToKvPool &cache,
    const std::vector<DeepseekV4MixedRow> &rows) const {
  if (rows.empty() || input.dim() != 2 || positions.dim() != 1 ||
      input.size(0) != positions.size(0))
    throw std::invalid_argument("invalid DeepSeek mixed attention inputs");
  if (!rows.front().prefill_metadata)
    throw std::invalid_argument("mixed batch is missing its prefill metadata");
  const DeepseekV4MqaPrepared prepared_batch =
      prepare(input, positions, true, false);
  // The whole ForwardBatch is projected once, before slicing any
  // request-local cache workspace, and so is the indexer query.
  DeepseekIndexerQuery prepared_indexer_batch;
  if (rows.size() > 1 && compress_ratio_ == 4) {
    prepared_indexer_batch =
        prepare_indexer_query(input, prepared_batch.q_lora, positions);
  }
  return project_attention_output(
      forward_mixed_attention(input, positions, cache, rows, prepared_batch,
                              prepared_indexer_batch),
      positions);
}

at::Tensor DeepseekV4MqaAttention::forward_mixed_attention(
    const at::Tensor &input, const at::Tensor &positions,
    DeepseekV4TokenToKvPool &cache,
    const std::vector<DeepseekV4MixedRow> &rows,
    const DeepseekV4MqaPrepared &prepared_batch,
    const DeepseekIndexerQuery &prepared_indexer_batch) const {
  if (rows.empty() || input.dim() != 2 || positions.dim() != 1 ||
      input.size(0) != positions.size(0) || !rows.front().prefill_metadata)
    throw std::invalid_argument("invalid DeepSeek mixed attention inputs");
  const bool batched = rows.size() > 1 && !row_sparse_prefill_requested();
  std::vector<DeepseekPrefillCompressSlice> compress_slices;
  if (rows.size() > 1 && compress_ratio_ != 0) {
    const DSV4PrefillMetadata &batch_meta = *rows.front().prefill_metadata;
    const DeepseekCompressPrefillMetadata &batch_plan =
        compress_ratio_ == 4 ? batch_meta.c4_compress_metadata
                             : batch_meta.c128_compress_metadata;
    const at::Tensor &store_locations =
        compress_ratio_ == 4 ? batch_meta.c4_out_loc : batch_meta.c128_out_loc;
    if (!store_locations.defined() || store_locations.numel() != input.size(0))
      throw std::invalid_argument("mixed batch is missing packed compressor locations");
    const at::Tensor score_input =
        ops_->linear_bf16_fp32(input, compressor_wkv_gate_);
    DeepseekCompressPrefillResult packed = ops_->compress_prefill_paged(
        score_input, compressor_ape_, cache.attention_state_pool(layer_id_),
        batch_plan, config_->head_dim, compress_ratio_);
    DeepseekCompressPrefillResult packed_index;
    const bool pack_index = compress_ratio_ == 4;
    if (pack_index) {
      const at::Tensor index_score =
          ops_->linear_bf16_fp32(input, indexer_compressor_wkv_gate_);
      packed_index =
          ops_->compress_prefill_paged(index_score, indexer_compressor_ape_,
                                       cache.indexer_state_pool(layer_id_),
                                       batch_meta.c4_compress_metadata, 128, 4);
    }
    const std::int64_t compressed_page_size =
        cache.layout().page_size / compress_ratio_;
    ops_->compress_norm_rope_store(
        packed.compressed, packed.plan, compressor_norm_weight_, freqs_real_,
        store_locations, cache.compressed_buffer(layer_id_),
        compressed_page_size, compress_ratio_, config_->rms_norm_eps, false);
    if (pack_index) {
      ops_->compress_norm_rope_store(
          packed_index.compressed, packed_index.plan,
          indexer_compressor_norm_weight_, freqs_real_, store_locations,
          cache.indexer_buffer(layer_id_), 64, 4, config_->rms_norm_eps, false);
    }
    if (batched)
      return forward_mixed_batched(input, positions, cache, rows, prepared_batch,
                                   prepared_indexer_batch);
    std::int64_t cursor = 0;
    compress_slices.resize(rows.size());
    for (std::size_t row = 0; row < rows.size(); ++row) {
      const std::int64_t end = cache.sequence_length(rows[row].request);
      const std::int64_t prefix = end - rows[row].length;
      const std::int64_t count = end / compress_ratio_ - prefix / compress_ratio_;
      compress_slices[row].compressed =
          packed.compressed.narrow(0, cursor, count);
      compress_slices[row].plan = packed.plan.narrow(0, cursor, count);
      compress_slices[row].batch_stored = true;
      if (pack_index) {
        compress_slices[row].index_compressed =
            packed_index.compressed.narrow(0, cursor, count);
        compress_slices[row].index_plan =
            packed_index.plan.narrow(0, cursor, count);
      }
      cursor += count;
    }
  }
  if (batched)
    return forward_mixed_batched(input, positions, cache, rows, prepared_batch,
                                 prepared_indexer_batch);
  std::vector<SparsePrefillPlan> plans(rows.size());
  std::int64_t covered = 0;
  std::int64_t total_keys = 0;
  std::int64_t index_width = 0;
  for (std::size_t row_index = 0; row_index < rows.size(); ++row_index) {
    const auto &row = rows[row_index];
    if (row.offset != covered || row.length <= 0 ||
        row.offset + row.length > input.size(0) || !row.prefill_metadata)
      throw std::invalid_argument("invalid DeepSeek mixed attention row");
    const auto slice = [&](const at::Tensor &tensor) {
      return tensor.narrow(0, row.offset, row.length);
    };
    const DeepseekV4MqaPrepared prepared_row{
        .q_lora = slice(prepared_batch.q_lora),
        .q = slice(prepared_batch.q),
        .kv_raw = slice(prepared_batch.kv_raw),
    };
    DeepseekIndexerQuery prepared_indexer_row;
    if (prepared_indexer_batch.query_fp8.defined()) {
      prepared_indexer_row = {
          .query_fp8 = slice(prepared_indexer_batch.query_fp8),
          .weights = slice(prepared_indexer_batch.weights),
      };
    }
    // The non-paged indexer requires a batch of one request; a multi-row
    // extend scores the paged cache.
    (void)forward_prefill_impl(
        input.narrow(0, row.offset, row.length).contiguous(),
        positions.narrow(0, row.offset, row.length).contiguous(), &cache,
        &row.request, &*row.prefill_metadata, &plans[row_index], &prepared_row,
        rows.size() == 1,
        compress_slices.empty() ? nullptr : &compress_slices[row_index],
        prepared_indexer_row.query_fp8.defined() ? &prepared_indexer_row : nullptr);
    covered += row.length;
    total_keys += plans[row_index].key_value.size(0);
    index_width = std::max(index_width, plans[row_index].indices.size(-1));
  }
  if (covered != input.size(0) ||
      total_keys > std::numeric_limits<std::int32_t>::max())
    throw std::invalid_argument("DeepSeek mixed sparse workspace is too large");

  // Sparse-prefill chunk cache: concatenate each request's
  // gathered KV workspace and rebase its query indices into that workspace.
  // The packaged FlashMLA sparse-prefill operator then runs once per packed
  // query chunk, regardless of the number of scheduler rows.
  std::vector<at::Tensor> keys;
  std::vector<at::Tensor> indices;
  std::vector<at::Tensor> lengths;
  keys.reserve(rows.size());
  indices.reserve(rows.size());
  lengths.reserve(rows.size());
  std::int64_t key_base = 0;
  for (const auto &plan : plans) {
    at::Tensor rebased = plan.indices;
    if (key_base != 0)
      rebased =
          at::where(rebased.ge(0),
                    rebased + static_cast<std::int32_t>(key_base), rebased);
    if (rebased.size(-1) < index_width)
      rebased =
          at::constant_pad_nd(rebased, {0, index_width - rebased.size(-1)}, -1);
    keys.push_back(plan.key_value);
    indices.push_back(std::move(rebased));
    lengths.push_back(plan.topk_length);
    key_base += plan.key_value.size(0);
  }
  // Each plan.query is an unchanged row view of this already packed tensor.
  // Re-concatenating them duplicates the padded FlashMLA query workspace.
  const at::Tensor &packed_query = prepared_batch.q;
  const at::Tensor packed_kv = at::cat(keys, 0).unsqueeze(1).contiguous();
  const at::Tensor packed_indices = at::cat(indices, 0).contiguous();
  const at::Tensor packed_lengths = at::cat(lengths, 0).contiguous();
  at::Tensor local_attention = at::empty(
      {covered, local_heads_, config_->head_dim}, packed_query.options());
  for (std::int64_t begin = 0; begin < covered;
       begin += kSparsePrefillQueryChunk) {
    const std::int64_t count =
        std::min<std::int64_t>(kSparsePrefillQueryChunk, covered - begin);
    auto attention = sparse_prefill(
        packed_query.narrow(0, begin, count), packed_kv,
        packed_indices.narrow(0, begin, count),
        1.0 / std::sqrt(static_cast<double>(config_->head_dim)),
        config_->head_dim, attention_sink_padded_,
        packed_lengths.narrow(0, begin, count));
    if (attention.empty())
      throw std::runtime_error(
          "FlashMLA mixed sparse prefill returned no output");
    local_attention.narrow(0, begin, count)
        .copy_(attention.front().narrow(1, 0, local_heads_));
  }
  if (std::getenv("QVAC_GRID_DEEPSEEK_VERIFY_PACKED_SPARSE")) {
    std::int64_t query_base = 0;
    for (const auto &plan : plans) {
      auto reference = sparse_prefill(
          plan.query, plan.key_value.unsqueeze(1), plan.indices,
          1.0 / std::sqrt(static_cast<double>(config_->head_dim)),
          config_->head_dim, attention_sink_padded_, plan.topk_length);
      if (reference.empty() ||
          !at::allclose(
              local_attention.narrow(0, query_base, plan.query.size(0)),
              reference.front().narrow(1, 0, local_heads_), 1e-2, 1e-2)) {
        throw std::runtime_error(
            "DeepSeek packed sparse attention differs from row reference");
      }
      query_base += plan.query.size(0);
    }
  }
  return local_attention;
}

at::Tensor DeepseekV4MqaAttention::forward_mixed_batched(
    const at::Tensor &input, const at::Tensor &positions,
    DeepseekV4TokenToKvPool &cache, const std::vector<DeepseekV4MixedRow> &rows,
    const DeepseekV4MqaPrepared &prepared,
    const DeepseekIndexerQuery &indexer_query) const {
  // Sparse prefill over one shared chunk cache: the same per-query indices
  // and KV values as the per-row path, gathered for every request at once.
  const DSV4PrefillMetadata &front = *rows.front().prefill_metadata;
  const DeepseekV4CacheLayout &layout = cache.layout();
  const std::int64_t page_size = layout.page_size;
  const std::int64_t window = config_->sliding_window;
  const std::int64_t tokens = input.size(0);
  const auto i32 = input.options().dtype(at::kInt);
  state_.flashmla_scheduler_metadata = at::Tensor{};
  state_.flashmla_num_splits = at::Tensor{};
  if (compress_ratio_ == 0) {
    state_.compressed_cache = at::Tensor{};
    state_.index_cache = at::Tensor{};
    state_.index_keys_fp8 = at::Tensor{};
    state_.index_key_scale = at::Tensor{};
  }
  state_.compressor_state = at::Tensor{};
  state_.index_compressor_state = at::Tensor{};
  if (!front.batched)
    front.batched = build_batched_sparse_prefill(cache, rows, positions, window);
  DSV4BatchedSparsePrefill &batch = *front.batched;
  if (batch.tokens != tokens || batch.requests != static_cast<std::int64_t>(rows.size()))
    throw std::logic_error("DeepSeek batched sparse prefill layout changed within a forward");

  const DSV4BatchedCompressedGather *gather =
      compress_ratio_ == 0 ? nullptr
                           : &ensure_batched_compressed(batch, cache, rows, positions,
                                                        compress_ratio_);
  const std::int64_t compressed_rows = gather ? gather->count : 0;
  const std::int64_t workspace_rows = compressed_rows + batch.total_swa;
  if (!batch.workspace.defined() || batch.workspace.size(0) < workspace_rows)
    batch.workspace = at::empty({workspace_rows, 1, config_->head_dim},
                                input.options().dtype(at::kBFloat16));
  const at::Tensor workspace = batch.workspace.narrow(0, 0, workspace_rows);

  const auto& swa_cache = dspark_cache_ ? cache.dspark_swa_buffer(layer_id_)
                                        : cache.swa_buffer(layer_id_);
  // Write every extend token so later radix hits can use earlier pages.
  ops_->kv_norm_rope_store(prepared.kv_raw, *kv_norm_weight_, freqs_real_,
                           positions, batch.chunk_locations, swa_cache,
                           config_->rms_norm_eps);
  at::Tensor swa_region = workspace.narrow(0, compressed_rows, batch.total_swa);
  if (batch.total_tail == 0) {
    (void)ops_->dequantize_k_cache_paged(swa_cache, batch.chunk_locations,
                                         layout.swa_page_size, swa_region);
  } else {
    swa_region.index_copy_(
        0, batch.tail_rows,
        ops_->dequantize_k_cache_paged(swa_cache, batch.tail_locations,
                                       layout.swa_page_size));
    swa_region.index_copy_(
        0, batch.chunk_rows,
        ops_->dequantize_k_cache_paged(swa_cache, batch.chunk_locations,
                                       layout.swa_page_size));
  }
  if (compressed_rows != 0) {
    (void)ops_->dequantize_k_cache_paged(
        cache.compressed_buffer(layer_id_), gather->flat_locations,
        page_size / compress_ratio_, workspace.narrow(0, 0, compressed_rows));
  }

  at::Tensor indices;
  at::Tensor lengths;
  if (compress_ratio_ == 0) {
    if (!batch.c0_indices.defined()) {
      std::tie(batch.c0_indices, batch.c0_lengths) = ops_->combine_topk_swa_indices(
          at::zeros({tokens, 1}, i32), batch.query_start_loc, batch.query_pos,
          batch.sequence_lengths, batch.gather_lengths,
          at::zeros({batch.requests}, i32), batch.swa_offsets, 1, window, 0);
    }
    indices = batch.c0_indices;
    lengths = batch.c0_lengths;
  } else if (compress_ratio_ == 128) {
    auto &c128 = batch.compressed.at(128);
    if (!c128.combined_indices.defined()) {
      // Once per forward, one launch per request: C128's combined width
      // follows each request's compressed length, and the single-request
      // kernels for every width are compiled at load; a batched launch
      // would need one more specialization per width and request count.
      constexpr std::int64_t kAlignment = 128;
      const std::int64_t width =
          (c128.max_per_request + window + kAlignment - 1) / kAlignment * kAlignment;
      c128.combined_indices = at::full({tokens, width}, -1, i32);
      c128.combined_lengths = at::empty({tokens}, i32);
      // Each request's scalars and positions start on a 16-byte boundary,
      // the alignment the load-time specializations were compiled for.
      constexpr std::int64_t kBlock = 4;
      const auto aligned = [](std::int64_t n) { return (n + kBlock - 1) / kBlock * kBlock; };
      std::vector<std::int64_t> scalars(rows.size() * 5 * kBlock, 0), position_rows;
      std::vector<std::int64_t> position_offsets(rows.size());
      position_rows.reserve(tokens);
      std::int64_t compressed_base = 0, swa_offset = 0, padded = 0;
      for (std::size_t r = 0; r < rows.size(); ++r) {
        const std::int64_t sequence_length = cache.sequence_length(rows[r].request);
        const std::int64_t gather_length =
            std::min<std::int64_t>(sequence_length, rows[r].length + window - 1);
        std::int64_t *block = scalars.data() + r * 5 * kBlock;
        block[1] = rows[r].length;
        block[kBlock] = sequence_length;
        block[2 * kBlock] = gather_length;
        block[3 * kBlock] = compressed_base;
        block[4 * kBlock] = c128.count + swa_offset;
        position_offsets[r] = padded;
        for (std::int64_t j = 0; j < rows[r].length; ++j) position_rows.push_back(padded + j);
        compressed_base += sequence_length / 128;
        swa_offset += gather_length;
        padded += aligned(rows[r].length);
      }
      auto device = upload_int64({&scalars, &position_rows}, positions.device());
      const at::Tensor metadata = device[0].to(at::kInt);
      const at::Tensor padded_positions =
          at::zeros({std::max<std::int64_t>(padded, 1)}, i32)
              .index_copy_(0, device[1], batch.query_pos);
      for (std::size_t r = 0; r < rows.size(); ++r) {
        const std::int64_t top_k = cache.sequence_length(rows[r].request) / 128;
        const std::int64_t offset = rows[r].offset;
        const std::int64_t length = rows[r].length;
        const std::int64_t base = static_cast<std::int64_t>(r) * 5 * kBlock;
        const auto scalar = [&](std::int64_t field) {
          return metadata.narrow(0, base + field * kBlock, 1);
        };
        const at::Tensor sequential =
            top_k == 0 ? at::zeros({length, 1}, i32)
                       : at::arange(top_k, i32).unsqueeze(0).expand({length, top_k})
                             .contiguous();
        // Requests below the first C128 boundary attend to their window only.
        auto [row_indices, row_lengths] = ops_->combine_topk_swa_indices(
            sequential, metadata.narrow(0, base, 2),
            padded_positions.narrow(0, position_offsets[r], length), scalar(1),
            scalar(2), scalar(3), scalar(4), top_k == 0 ? 1 : 128, window, top_k);
        c128.combined_indices.narrow(0, offset, length)
            .narrow(1, 0, row_indices.size(1))
            .copy_(row_indices);
        c128.combined_lengths.narrow(0, offset, length).copy_(row_lengths);
      }
    }
    indices = c128.combined_indices;
    lengths = c128.combined_lengths;
  } else {
    // The paged C4 indexer over the whole EXTEND (indexer metadata with a
    // [tokens, max_pages] page table), then the dual-output top-k per logits
    // row chunk.
    if (!batch.c4_key_end.defined()) {
      batch.c4_key_end =
          at::floor_divide(batch.query_pos + 1, 4).to(at::kInt).contiguous();
      std::vector<std::int64_t> slots, starts, valid;
      std::int64_t pages = 1;
      for (const auto &row : rows)
        pages = std::max<std::int64_t>(
            pages, (cache.reserved_length(row.request) + page_size - 1) / page_size);
      for (const auto &row : rows) {
        const std::int64_t own =
            (cache.reserved_length(row.request) + page_size - 1) / page_size;
        for (std::int64_t p = 0; p < pages; ++p) {
          slots.push_back(row.request.request.slot);
          starts.push_back(p < own ? p * page_size : 0);
          valid.push_back(p < own ? 1 : 0);
        }
      }
      auto device = upload_int64({&slots, &starts, &valid}, positions.device());
      const at::Tensor table =
          (at::floor_divide(full_locations(cache, device[0], device[1]), page_size) *
           device[2]).view({batch.requests, pages});
      batch.c4_page_table =
          table.index_select(0, batch.row_requests).to(at::kInt).contiguous();
    }
    const at::Tensor &key_end = batch.c4_key_end;
    const std::int64_t width = batch.c4_page_table.size(1) * 64;
    const at::Tensor index_cache = cache.indexer_buffer(layer_id_);
    const at::Tensor index_weights =
        indexer_query.weights.squeeze(-1).to(at::kFloat).contiguous();
    const bool stream_capturing =
        cuda_stream_is_capturing(c10::cuda::getCurrentCUDAStream(device_index_));
    if (!front.mqa_logits_budget_decided) {
      front.mqa_logits_budget_decided = true;
      if (!stream_capturing && mqa_logits::needs_budget_check(tokens, width))
        front.mqa_logits_budget_bytes =
            mqa_logits::budget_bytes(device_index_, front.mem_fraction_static, true);
    }
    std::int64_t rows_per_chunk = tokens;
    if (front.mqa_logits_budget_bytes) {
      const std::int64_t budget = *front.mqa_logits_budget_bytes;
      if (mqa_logits::should_chunk(tokens, width, [budget] { return budget; }).first) {
        if (const auto chunk_rows =
                mqa_logits::rows_per_chunk(tokens, mqa_logits::row_bytes(width), budget))
          rows_per_chunk = *chunk_rows;
      }
    }
    at::Tensor selected;
    if (rows_per_chunk < tokens)
      selected = at::empty({tokens, config_->index_topk}, i32);
    for (std::int64_t row_begin = 0; row_begin < tokens; row_begin += rows_per_chunk) {
      const std::int64_t row_count = std::min(rows_per_chunk, tokens - row_begin);
      auto &chunk = batch.c4_chunks[row_begin];
      if (!chunk.scheduler_metadata.defined()) {
        chunk.physical_page_table =
            batch.c4_page_table.narrow(0, row_begin, row_count).contiguous();
        chunk.context_lengths =
            key_end.narrow(0, row_begin, row_count).unsqueeze(1).contiguous();
        chunk.scheduler_metadata = ops_->paged_mqa_metadata(chunk.context_lengths);
        chunk.paged_identity_table =
            at::arange((width + 63) / 64, i32).repeat({row_count, 1}).contiguous();
      }
      const at::Tensor row_key_end = key_end.narrow(0, row_begin, row_count).contiguous();
      const at::Tensor score = deep_gemm_->fp8_paged_mqa_logits(
          indexer_query.query_fp8.narrow(0, row_begin, row_count).unsqueeze(1).contiguous(),
          index_cache, index_weights.narrow(0, row_begin, row_count).contiguous(),
          chunk.context_lengths, chunk.physical_page_table, chunk.scheduler_metadata,
          width);
      at::Tensor plan = at::empty({row_count + 1, 2}, row_key_end.options());
      ops_->plan_topk_v2(row_key_end, plan);
      at::Tensor row_selected = ops_->topk_transform_c4_v2_dual(
          score, row_key_end, chunk.paged_identity_table, plan, 64).second;
      if (rows_per_chunk < tokens)
        selected.narrow(0, row_begin, row_count).copy_(row_selected);
      else
        selected = std::move(row_selected);
    }
    std::tie(indices, lengths) = ops_->combine_topk_swa_indices(
        selected, batch.query_start_loc, batch.query_pos, batch.sequence_lengths,
        batch.gather_lengths, gather->compressed_base, gather->swa_base, 4, window);
  }

  at::Tensor local_attention =
      at::empty({tokens, local_heads_, config_->head_dim}, prepared.q.options());
  const at::Tensor packed_indices = indices.unsqueeze(1);
  for (std::int64_t begin = 0; begin < tokens; begin += kSparsePrefillQueryChunk) {
    const std::int64_t count = std::min<std::int64_t>(kSparsePrefillQueryChunk, tokens - begin);
    auto attention = sparse_prefill(
        prepared.q.narrow(0, begin, count), workspace,
        packed_indices.narrow(0, begin, count),
        1.0 / std::sqrt(static_cast<double>(config_->head_dim)), config_->head_dim,
        attention_sink_padded_, lengths.narrow(0, begin, count));
    if (attention.empty())
      throw std::runtime_error("FlashMLA batched sparse prefill returned no output");
    local_attention.narrow(0, begin, count)
        .copy_(attention.front().narrow(1, 0, local_heads_));
  }
  return local_attention;
}

at::Tensor DeepseekV4MqaAttention::forward_prefill_impl(
    const at::Tensor &input, const at::Tensor &positions,
    DeepseekV4TokenToKvPool *cache, const DeepseekV4RequestAllocation *request,
    const DSV4PrefillMetadata *metadata, SparsePrefillPlan *deferred,
    const DeepseekV4MqaPrepared *prepared_override, bool single_request,
    const DeepseekPrefillCompressSlice *compress_slice,
    const DeepseekIndexerQuery *indexer_query_override,
    at::Tensor *local_attention_out) const {
  DeepseekV4MqaPrepared prepared = prepared_override
                                       ? *prepared_override
                                       : prepare(input, positions, true, false);
  const std::int64_t tokens = input.size(0);
  const bool pooled = cache != nullptr;
  const DeepseekV4CacheLayout &layout =
      pooled ? cache->layout() : DeepseekV4CacheLayout::packaged_defaults();
  const std::int64_t page_size = layout.page_size;
  const std::int64_t page_bytes = layout.kv_bytes_per_page_padded;
  // The reserved extent can include a speculative window. The prefix is the
  // committed length before this chunk, which commit() just advanced by
  // `tokens`, so subtracting the chunk recovers it. A reserved window that
  // was never committed does not move this value.
  const std::int64_t sequence_length =
      pooled && request != nullptr ? cache->sequence_length(*request) : tokens;
  const std::int64_t prefix_length = sequence_length - tokens;
  if (pooled && (request == nullptr || !cache->active(*request) ||
                 prefix_length < 0 || metadata == nullptr)) {
    throw std::invalid_argument(
        "DeepSeek pooled prefill requires a reserved request extent");
  }
  const std::int64_t capacity =
      pooled ? cache->max_context_length() : std::max(tokens, state_.capacity);
  const std::int64_t pages = (tokens + page_size - 1) / page_size;
  if (!pooled) {
    state_.capacity = capacity;
    state_.sequence_length = tokens;
  }
  state_.flashmla_scheduler_metadata = at::Tensor{};
  state_.flashmla_num_splits = at::Tensor{};
  const std::int64_t swa_gather_length =
      pooled ? std::min<std::int64_t>(sequence_length,
                                      tokens + config_->sliding_window - 1)
             : tokens;
  // The metadata lives in forward_prefill/forward_mixed, never in layer
  // state. As with DSV4AttnMetadata's decode plans, materialize each view on
  // its first consumer and reuse it for the remaining layers of this forward.
  DSV4PrefillMetadata local_metadata;
  const DSV4PrefillMetadata &prefill = metadata ? *metadata : local_metadata;
  auto &ratio_metadata = prefill.ratios[compress_ratio_];
  if (!prefill.query_start.defined()) {
    const auto i32 = input.options().dtype(at::kInt);
    prefill.query_start = at::tensor(
        std::vector<std::int32_t>{0, static_cast<std::int32_t>(tokens)}, i32);
    prefill.sequence_lengths = at::full({1}, sequence_length, i32);
    prefill.gather_lengths = at::full({1}, swa_gather_length, i32);
    prefill.compressed_base = at::zeros({1}, i32);
  }
  if (pooled) {
    const auto& swa_cache = dspark_cache_ ? cache->dspark_swa_buffer(layer_id_)
                                          : cache->swa_buffer(layer_id_);
    // Every extend token is written to its paged SWA location. The
    // radix tree can keep an earlier page boundary as a prefix hit.
    if (!prefill.gathered_swa_locations.defined()) {
      const at::Tensor gathered_positions =
          at::arange(sequence_length - swa_gather_length, sequence_length,
                     positions.options());
      prefill.gathered_swa_locations =
          cache->swa_locations(*request, gathered_positions);
    }
    const auto& gathered_locations = prefill.gathered_swa_locations;
    const at::Tensor write_locations =
        gathered_locations.narrow(0, swa_gather_length - tokens, tokens);
    ops_->kv_norm_rope_store(prepared.kv_raw, *kv_norm_weight_, freqs_real_,
                             positions, write_locations, swa_cache,
                             config_->rms_norm_eps);
    prepared.kv =
        ops_->dequantize_k_cache_paged(swa_cache, gathered_locations,
                                       layout.swa_page_size)
            .squeeze(1);
  } else {
    state_.swa_cache =
        at::zeros({pages, page_bytes}, input.options().dtype(at::kByte));
    const at::Tensor cache_locations =
        at::arange(tokens, input.options().dtype(at::kInt));
    ops_->kv_norm_rope_store(prepared.kv_raw, *kv_norm_weight_, freqs_real_,
                             positions, cache_locations, state_.swa_cache,
                             config_->rms_norm_eps);
    prepared.kv =
        ops_->dequantize_k_cache_paged(state_.swa_cache, cache_locations, page_size)
            .squeeze(1);
  }

  at::Tensor attention_kv = prepared.kv;
  std::int64_t compressed_tokens = 0;
  at::Tensor c4_combined_indices;
  at::Tensor c4_combined_lens;
  at::Tensor c128_combined_indices;
  at::Tensor c128_combined_lens;
  if (compress_ratio_ != 0) {
    at::Tensor score_input;
    if (!(pooled && compress_slice != nullptr)) {
      score_input = ops_->linear_bf16_fp32(input, compressor_wkv_gate_);
    }
    DeepseekCompressPrefillResult compressed;
    if (pooled && compress_slice != nullptr) {
      compressed.compressed = compress_slice->compressed;
      compressed.plan = compress_slice->plan;
      compressed.state = cache->attention_state_pool(layer_id_);
    } else if (pooled) {
      const DeepseekCompressPrefillMetadata &compress_metadata =
          compress_ratio_ == 4 ? metadata->c4_compress_metadata
                               : metadata->c128_compress_metadata;
      compressed = ops_->compress_prefill_paged(
          score_input, compressor_ape_, cache->attention_state_pool(layer_id_),
          compress_metadata, config_->head_dim, compress_ratio_);
    } else {
      compressed = ops_->compress_prefill_contiguous(
          score_input, compressor_ape_, config_->head_dim, compress_ratio_);
    }
    const std::int64_t valid_compressed_tokens =
        sequence_length / compress_ratio_ - prefix_length / compress_ratio_;
    if (pooled && compress_slice == nullptr) {
      compressed.compressed =
          compressed.compressed.narrow(0, 0, valid_compressed_tokens);
      compressed.plan = compressed.plan.narrow(0, 0, valid_compressed_tokens);
    }
    compressed_tokens = pooled ? sequence_length / compress_ratio_
                               : compressed.compressed.size(0);
    const std::int64_t compressed_page_size = page_size / compress_ratio_;
    const std::int64_t compressed_page_bytes =
        layout.kv_page_bytes_padded(compressed_page_size);
    const std::int64_t compressed_capacity = capacity / compress_ratio_;
    const std::int64_t compressed_pages = std::max<std::int64_t>(
        (compressed_capacity + compressed_page_size - 1) / compressed_page_size,
        1);
    at::Tensor compressed_cache;
    if (pooled) {
      compressed_cache = cache->compressed_buffer(layer_id_);
      state_.compressor_state = at::Tensor{};
    } else {
      state_.compressed_cache =
          at::zeros({compressed_pages, compressed_page_bytes},
                    input.options().dtype(at::kByte));
      compressed_cache = state_.compressed_cache;
      state_.compressor_state = compressed.state;
    }
    if (!ratio_metadata.compressed_locations.defined()) {
      const at::Tensor compressed_positions =
          at::arange(compressed_tokens, input.options().dtype(at::kLong)) *
              compress_ratio_ + (compress_ratio_ - 1);
      ratio_metadata.compressed_locations = pooled
          ? cache->compressed_locations(*request, compressed_positions,
                                        compress_ratio_).to(at::kInt)
          : at::arange(compressed_tokens, input.options().dtype(at::kInt));
      ratio_metadata.swa_base = at::full(
          {1}, compressed_tokens, input.options().dtype(at::kInt));
    }
    const at::Tensor &compressed_locations = ratio_metadata.compressed_locations;
    at::Tensor store_locations;
    if (!(compress_slice && compress_slice->batch_stored)) {
      if (!ratio_metadata.store_locations.defined()) {
        ratio_metadata.store_locations = pooled
            ? cache->compressed_locations(*request, positions, compress_ratio_)
            : compressed_locations.to(at::kLong);
      }
      store_locations = ratio_metadata.store_locations;
      ops_->compress_norm_rope_store(
          compressed.compressed, compressed.plan, compressor_norm_weight_,
          freqs_real_, store_locations, compressed_cache, compressed_page_size,
          compress_ratio_, config_->rms_norm_eps);
    }
    if (compressed_tokens != 0) {
      attention_kv =
          at::cat({ops_->dequantize_k_cache_paged(
                           compressed_cache, compressed_locations.to(at::kInt),
                           compressed_page_size)
                       .squeeze(1),
                   prepared.kv},
                  0);
    }

    if (compress_ratio_ == 4 && compressed_tokens != 0) {
      at::Tensor index_score_input;
      if (!(pooled && compress_slice != nullptr)) {
        index_score_input =
            ops_->linear_bf16_fp32(input, indexer_compressor_wkv_gate_);
      }
      DeepseekCompressPrefillResult index_compressed;
      if (pooled && compress_slice != nullptr) {
        index_compressed.compressed = compress_slice->index_compressed;
        index_compressed.plan = compress_slice->index_plan;
        index_compressed.state = cache->indexer_state_pool(layer_id_);
      } else if (pooled) {
        index_compressed = ops_->compress_prefill_paged(
            index_score_input, indexer_compressor_ape_,
            cache->indexer_state_pool(layer_id_),
            metadata->c4_compress_metadata, 128, 4);
        index_compressed.compressed =
            index_compressed.compressed.narrow(0, 0, valid_compressed_tokens);
        index_compressed.plan =
            index_compressed.plan.narrow(0, 0, valid_compressed_tokens);
      } else {
        index_compressed = ops_->compress_prefill_contiguous(
            index_score_input, indexer_compressor_ape_, 128, 4);
      }
      if (pooled) {
        state_.index_compressor_state = at::Tensor{};
      } else {
        state_.index_compressor_state = index_compressed.state;
      }
      const std::int64_t index_page_tokens = layout.index_page_tokens();
      const std::int64_t persistent_index_length =
          ((std::max<std::int64_t>(compressed_capacity, 1) + index_page_tokens -
            1) /
           index_page_tokens) *
          index_page_tokens;
      // Non-paged indexer plan for a single EXTEND request:
      // gather only the active C4 keys and bound the logits workspace by the
      // active length rounded to the C4 page size.  Persistent storage still
      // covers the configured context for subsequent decode.
      const std::int64_t max_index_length =
          ((compressed_tokens + index_page_tokens - 1) / index_page_tokens) *
          index_page_tokens;
      const std::int64_t index_pages = std::max<std::int64_t>(
          (max_index_length + index_page_tokens - 1) / index_page_tokens, 1);
      at::Tensor index_cache;
      if (pooled) {
        index_cache = cache->indexer_buffer(layer_id_);
      } else {
        state_.index_cache =
            at::zeros({std::max<std::int64_t>(
                           persistent_index_length / index_page_tokens, 1),
                       layout.index_page_bytes()},
                      input.options().dtype(at::kByte));
        index_cache = state_.index_cache;
      }
      at::Tensor index_locations = store_locations;
      if (!(compress_slice && compress_slice->batch_stored)) {
        ops_->compress_norm_rope_store(
            index_compressed.compressed, index_compressed.plan,
            indexer_compressor_norm_weight_, freqs_real_, index_locations,
            index_cache, 64, 4, config_->rms_norm_eps);
      }
      DeepseekIndexerQuery quantized_query = indexer_query_override
          ? *indexer_query_override
          : prepare_indexer_query(input, prepared.q_lora, positions);
      if (!prefill.c4_key_end.defined()) {
        prefill.c4_key_end =
            at::floor_divide(positions.to(at::kInt) + 1, 4).contiguous();
      }
      const at::Tensor &key_end = prefill.c4_key_end;
      at::Tensor index_weights_fp32 =
          quantized_query.weights.squeeze(-1).to(at::kFloat).contiguous();
      // The prefill indexer is scored with the non-paged DeepGEMM kernel over
      // a gathered contiguous key buffer only for a single EXTEND request
      // with at least SGLANG_OPT_DSV4_NONPAGED_INDEXER_MIN_QUERY_TOKENS query
      // rows outside graph capture. Every other extend scores the paged index
      // cache with fp8_paged_mqa_logits over the indexer metadata's
      // [tokens, max_pages] page table and c4_topk_lengths_raw. The
      // single-request cache has no paged pool and always gathers.
      const bool stream_capturing = cuda_stream_is_capturing(
          c10::cuda::getCurrentCUDAStream(device_index_));
      const bool nonpaged_indexer =
          !pooled || (single_request && nonpaged_indexer_enabled() &&
                      tokens >= nonpaged_indexer_min_query_tokens() &&
                      !stream_capturing);
      const bool verify_paged_indexer =
          pooled &&
          std::getenv("QVAC_GRID_DEEPSEEK_VERIFY_PAGED_INDEXER") != nullptr;
      at::Tensor index_keys_fp8;
      at::Tensor index_key_scale;
      const auto prepare_nonpaged_keys = [&]() {
        if (index_keys_fp8.defined())
          return;
        at::Tensor page_indices;
        if (pooled) {
          if (!prefill.c4_page_table.defined()) {
            prefill.c4_page_table =
                cache->compressed_page_table(*request).to(at::kInt).contiguous();
          }
          page_indices = prefill.c4_page_table;
        } else {
          page_indices = at::arange(index_pages, input.options().dtype(at::kInt))
                             .unsqueeze(0);
        }
        // The indexer gathers the active compressed extent in one Triton
        // launch. No persistent per-request copy of the paged cache.
        auto [key_bytes, scale_bytes] = ops_->gather_index_k_scale(
            index_cache, page_indices, key_end.narrow(0, tokens - 1, 1),
            compressed_tokens, compressed_tokens, 64, config_->index_head_dim);
        index_keys_fp8 = key_bytes.view(at::kFloat8_e4m3fn);
        index_key_scale = scale_bytes.view(at::kFloat).squeeze(-1);
        if (!pooled) {
          // The standalone reference decoder appends to contiguous storage.
          state_.index_keys_fp8 = at::zeros(
              {persistent_index_length, config_->index_head_dim},
              input.options().dtype(at::kFloat8_e4m3fn));
          state_.index_key_scale = at::zeros(
              {persistent_index_length}, input.options().dtype(at::kFloat));
          state_.index_keys_fp8.narrow(0, 0, compressed_tokens).copy_(index_keys_fp8);
          state_.index_key_scale.narrow(0, 0, compressed_tokens).copy_(index_key_scale);
        }
      };
      const auto score_nonpaged =
          [&](std::int64_t row_begin, std::int64_t row_count,
              const at::Tensor &row_key_end) -> at::Tensor {
        prepare_nonpaged_keys();
        at::Tensor key_start =
            at::zeros({row_count}, input.options().dtype(at::kInt));
        // The SGL Top-K kernel synthesizes sequential indices for rows whose
        // compressed length is <= K without reading their logits, so the
        // non-paged plan hands DeepGEMM an empty range for them.
        at::Tensor logits_key_end =
            at::where(
                row_key_end.gt(static_cast<std::int32_t>(config_->index_topk)),
                row_key_end, key_start)
                .contiguous();
        at::Tensor score = deep_gemm_->fp8_mqa_logits(
            quantized_query.query_fp8.narrow(0, row_begin, row_count)
                .contiguous(),
            index_keys_fp8, index_key_scale,
            index_weights_fp32.narrow(0, row_begin, row_count).contiguous(),
            key_start, logits_key_end, max_index_length);
        // Non-paged MQA logits: clean_logits=False and no mask; the top-k
        // reads each row only below its compressed length.
        return score;
      };
      at::Tensor paged_table_base;
      if (pooled && (!nonpaged_indexer || verify_paged_indexer)) {
        if (!prefill.c4_page_table.defined()) {
          prefill.c4_page_table =
              cache->compressed_page_table(*request).to(at::kInt).contiguous();
        }
        paged_table_base = prefill.c4_page_table;
      }
      const std::int64_t paged_score_width =
          paged_table_base.defined() ? paged_table_base.size(1) * 64 : 0;
      const auto score_paged =
          [&](std::int64_t row_begin, std::int64_t row_count,
              const at::Tensor &row_key_end) -> at::Tensor {
        // Mirror decode: the active compressed page table bounds the fp32
        // logits workspace, and the logits columns stay in request-local
        // (logical) key order; the physical table only locates the pages.
        auto &chunk = prefill.c4_indexer_chunks[row_begin];
        if (!chunk.scheduler_metadata.defined()) {
          chunk.physical_page_table =
              paged_table_base.repeat({row_count, 1}).contiguous();
          chunk.context_lengths = row_key_end.unsqueeze(1).contiguous();
          chunk.scheduler_metadata =
              ops_->paged_mqa_metadata(chunk.context_lengths);
        }
        return deep_gemm_->fp8_paged_mqa_logits(
            quantized_query.query_fp8.narrow(0, row_begin, row_count)
                .unsqueeze(1)
                .contiguous(),
            index_cache,
            index_weights_fp32.narrow(0, row_begin, row_count).contiguous(),
            chunk.context_lengths, chunk.physical_page_table,
            chunk.scheduler_metadata, paged_score_width);
      };
      // Top-k for extend/prefill: plan_topk_v2 over the rows' compressed
      // lengths (the cached whole-batch plan, or one per row chunk), then
      // topk_transform_paged_v2 with c4_sparse_raw_indices (dual-output mode).
      // Besides selecting the long rows, it emits the sequential indices for
      // causal rows whose compressed length is <= K. Prefill consumes only the
      // raw (request-local) indices, which the sparse-prefill workspace and
      // combine_topk_swa_indices take; both logits kernels index their columns
      // by request-local key position. The page-table output does not depend on
      // the raw selection or its order, so an identity table stands in for the
      // physical one.
      const auto select_topk = [&](const at::Tensor &score,
                                   const at::Tensor &row_key_end,
                                   std::int64_t row_begin, bool nonpaged) {
        auto &chunk = prefill.c4_indexer_chunks[row_begin];
        at::Tensor &page_table = nonpaged ? chunk.nonpaged_identity_table
                                         : chunk.paged_identity_table;
        if (!page_table.defined()) {
          page_table =
              at::arange((score.size(1) + 63) / 64,
                         input.options().dtype(at::kInt))
                  .repeat({score.size(0), 1}).contiguous();
        }
        at::Tensor plan = at::empty({row_key_end.size(0) + 1, 2},
                                    row_key_end.options());
        ops_->plan_topk_v2(row_key_end, plan);
        return ops_->topk_transform_c4_v2_dual(score, row_key_end, page_table,
                                               plan, 64)
            .second;
      };
      // Logits row chunking (mqa_logits_utils): decided once per forward, over
      // the batch's rows and its paged width max_compressed_seq_len, whether a
      // free-memory budget applies (rows * cols >= 8e6, outside graph capture);
      // the paged path chunks when rows * cols * 4 exceeds it, the non-paged
      // plan when its [rows, align256(max_seqlen_k)] logits do. One chunk of
      // logits is live at a time and every chunk gets its own top-k plan. The
      // debug cross-check (QVAC_GRID_DEEPSEEK_VERIFY_PAGED_INDEXER) scores both
      // ways, so its rows carry both widths.
      const std::int64_t budget_cols =
          paged_score_width > 0 ? paged_score_width : max_index_length;
      if (!prefill.mqa_logits_budget_decided) {
        prefill.mqa_logits_budget_decided = true;
        if (!stream_capturing &&
            mqa_logits::needs_budget_check(tokens, budget_cols)) {
          prefill.mqa_logits_budget_bytes = mqa_logits::budget_bytes(
              device_index_, prefill.mem_fraction_static, true);
        }
      }
      std::int64_t rows_per_chunk = tokens;
      if (prefill.mqa_logits_budget_bytes) {
        const std::int64_t budget = *prefill.mqa_logits_budget_bytes;
        std::int64_t row_bytes = mqa_logits::row_bytes(
            nonpaged_indexer ? max_index_length : paged_score_width);
        if (verify_paged_indexer) {
          row_bytes += mqa_logits::row_bytes(nonpaged_indexer ? paged_score_width
                                                              : max_index_length);
        }
        const bool need_chunk =
            nonpaged_indexer ||
            mqa_logits::should_chunk(tokens, paged_score_width,
                                     [budget] { return budget; })
                .first;
        if (need_chunk) {
          if (const auto rows =
                  mqa_logits::rows_per_chunk(tokens, row_bytes, budget)) {
            rows_per_chunk = *rows;
          }
        }
      }
      at::Tensor selected = at::empty({tokens, config_->index_topk},
                                      input.options().dtype(at::kInt));
      for (std::int64_t row_begin = 0; row_begin < tokens;
           row_begin += rows_per_chunk) {
        const std::int64_t row_count =
            std::min(rows_per_chunk, tokens - row_begin);
        at::Tensor row_key_end =
            key_end.narrow(0, row_begin, row_count).contiguous();
        at::Tensor score = nonpaged_indexer
                               ? score_nonpaged(row_begin, row_count,
                                                row_key_end)
                               : score_paged(row_begin, row_count, row_key_end);
        at::Tensor row_selected =
            select_topk(score, row_key_end, row_begin, nonpaged_indexer);
        if (verify_paged_indexer) {
          at::Tensor reference_score =
              nonpaged_indexer
                  ? score_paged(row_begin, row_count, row_key_end)
                  : score_nonpaged(row_begin, row_count, row_key_end);
          verify_prefill_indexer_selection(
              row_selected, score,
              select_topk(reference_score, row_key_end, row_begin,
                          !nonpaged_indexer),
              reference_score, nonpaged_indexer, row_key_end);
        }
        selected.narrow(0, row_begin, row_count).copy_(row_selected);
      }
      if (!prefill.query_positions.defined())
        prefill.query_positions = positions.to(at::kInt).contiguous();
      std::tie(c4_combined_indices, c4_combined_lens) =
          ops_->combine_topk_swa_indices(
              selected, prefill.query_start, prefill.query_positions,
              prefill.sequence_lengths,
              prefill.gather_lengths, prefill.compressed_base,
              ratio_metadata.swa_base, 4);
    }
    if (compress_ratio_ == 128 && compressed_tokens != 0) {
      if (!ratio_metadata.indices.defined()) {
        const at::Tensor sequential =
            at::arange(compressed_tokens, input.options().dtype(at::kInt))
                .unsqueeze(0).expand({tokens, compressed_tokens}).contiguous();
        if (!prefill.query_positions.defined())
          prefill.query_positions = positions.to(at::kInt).contiguous();
        std::tie(ratio_metadata.indices, ratio_metadata.topk_length) =
            ops_->combine_topk_swa_indices(
                sequential, prefill.query_start, prefill.query_positions,
                prefill.sequence_lengths,
                prefill.gather_lengths, prefill.compressed_base,
                ratio_metadata.swa_base, 128);
      }
      c128_combined_indices = ratio_metadata.indices;
      c128_combined_lens = ratio_metadata.topk_length;
    }
  }

  if (compress_ratio_ == 0) {
    state_.compressed_cache = at::Tensor{};
    state_.compressor_state = at::Tensor{};
    state_.index_cache = at::Tensor{};
    state_.index_compressor_state = at::Tensor{};
    state_.index_keys_fp8 = at::Tensor{};
    state_.index_key_scale = at::Tensor{};
  }

  at::Tensor indices;
  at::Tensor topk_length;
  // Before the first C4 key exists, use the sequential SWA-only metadata
  // below instead of requiring the compressed-key Top-K result.
  if (compress_ratio_ == 4 && c4_combined_indices.defined() &&
      c4_combined_lens.defined()) {
    indices = c4_combined_indices.unsqueeze(1);
    topk_length = c4_combined_lens;
  } else if (compress_ratio_ == 128 && c128_combined_indices.defined() &&
             c128_combined_lens.defined()) {
    indices = c128_combined_indices.unsqueeze(1);
    topk_length = c128_combined_lens;
  } else if (ratio_metadata.indices.defined()) {
    indices = ratio_metadata.indices;
    topk_length = ratio_metadata.topk_length;
  } else {
    constexpr std::int64_t kIndexAlignment = 128;
    const std::int64_t sparse_compressed_capacity = compressed_tokens;
    const std::int64_t index_width =
        ((sparse_compressed_capacity + config_->sliding_window +
          kIndexAlignment - 1) /
         kIndexAlignment) *
        kIndexAlignment;
    at::Tensor indices_cpu =
        at::full({tokens, 1, index_width}, -1,
                 at::TensorOptions().device(at::kCPU).dtype(at::kInt));
    auto accessor = indices_cpu.accessor<std::int32_t, 3>();
    for (std::int64_t query = 0; query < tokens; ++query) {
      const std::int64_t absolute_position = prefix_length + query;
      const std::int64_t compressed_length =
          compress_ratio_ == 0 ? 0
                               : std::min<std::int64_t>(
                                     (absolute_position + 1) / compress_ratio_,
                                     sparse_compressed_capacity);
      for (std::int64_t key = 0; key < compressed_length; ++key)
        accessor[query][0][key] = static_cast<std::int32_t>(key);
      const std::int64_t swa_length = std::min<std::int64_t>(
          absolute_position + 1, config_->sliding_window);
      const std::int64_t swa_start = absolute_position + 1 - swa_length;
      for (std::int64_t key = 0; key < swa_length; ++key) {
        accessor[query][0][compressed_length + key] =
            static_cast<std::int32_t>(compressed_tokens + swa_start + key -
                                      (sequence_length - swa_gather_length));
      }
    }
    indices = indices_cpu.to(input.device(), true);
    at::Tensor positions64 =
        at::arange(prefix_length + 1, sequence_length + 1,
                   at::TensorOptions().device(input.device()).dtype(at::kLong));
    topk_length = at::minimum(
        positions64, at::full_like(positions64, config_->sliding_window));
    if (compress_ratio_ != 0) {
      topk_length +=
          at::minimum(at::floor_divide(positions64, compress_ratio_),
                      at::full_like(positions64, sparse_compressed_capacity));
    }
    topk_length = topk_length.to(at::kInt);
    ratio_metadata.indices = indices;
    ratio_metadata.topk_length = topk_length;
  }
  if (deferred) {
    if (!pooled)
      throw std::logic_error("deferred sparse prefill requires pooled cache");
    *deferred = SparsePrefillPlan{
        .query = prepared.q,
        .key_value = attention_kv,
        .indices = indices,
        .topk_length = topk_length,
    };
    return {};
  }
  // The full extend span goes to the packaged FlashMLA operator, split only
  // at the batch planner's 16K cap; 2K query slices would duplicate pad/copy
  // work for every attention layer.
  at::Tensor local_attention;
  if (tokens > kSparsePrefillQueryChunk) {
    local_attention = at::empty({tokens, local_heads_, config_->head_dim},
                                prepared.q.options());
  }
  for (std::int64_t begin = 0; begin < tokens;
       begin += kSparsePrefillQueryChunk) {
    const std::int64_t count =
        std::min<std::int64_t>(kSparsePrefillQueryChunk, tokens - begin);
    std::vector<at::Tensor> attention = sparse_prefill(
        prepared.q.narrow(0, begin, count), attention_kv.unsqueeze(1),
        indices.narrow(0, begin, count),
        1.0 / std::sqrt(static_cast<double>(config_->head_dim)),
        config_->head_dim, attention_sink_padded_,
        topk_length.narrow(0, begin, count));
    if (attention.empty())
      throw std::runtime_error("FlashMLA sparse prefill returned no output");
    if (tokens <= kSparsePrefillQueryChunk) {
      // The TP-head view goes directly to the output projection.
      local_attention = attention.front().narrow(1, 0, local_heads_);
    } else {
      local_attention.narrow(0, begin, count)
          .copy_(attention.front().narrow(1, 0, local_heads_));
    }
  }
  if (local_attention_out) {
    if (!pooled)
      throw std::logic_error("unprojected sparse prefill requires pooled cache");
    *local_attention_out = std::move(local_attention);
    return {};
  }
  at::Tensor projected =
      project_attention_output(std::move(local_attention), positions);
  // The SWA cache retains only the rolling window, not the complete prompt.
  // Keep one generated page (256 slots) so single-request decode has a
  // bounded residency while the prefill workspace dies at this layer
  // boundary. Pooled requests use the shared page allocator instead.
  if (!pooled && tokens > page_size) {
    at::Tensor rolling =
        at::zeros({1, page_bytes}, input.options().dtype(at::kByte));
    const std::int64_t retained = page_size;
    at::Tensor retained_locations = at::remainder(
        at::arange(tokens - retained, tokens, input.options().dtype(at::kInt)),
        page_size);
    ops_->kv_norm_rope_store(
        prepared.kv_raw.narrow(0, tokens - retained, retained).contiguous(),
        *kv_norm_weight_, freqs_real_,
        positions.narrow(0, tokens - retained, retained).contiguous(),
        retained_locations, rolling, config_->rms_norm_eps);
    state_.swa_cache = std::move(rolling);
  }
  return projected;
}

void DeepseekV4MqaAttention::reserve_single_request_cache(
    std::int64_t max_total_tokens) const {
  if (max_total_tokens <= 0 ||
      max_total_tokens > config_->max_position_embeddings) {
    throw std::invalid_argument(
        "invalid DeepSeek single-request cache capacity");
  }
  if (state_.sequence_length != 0) {
    throw std::logic_error(
        "DeepSeek cache capacity must be reserved before prefill");
  }
  state_.capacity = max_total_tokens;
}

void DeepseekV4MqaAttention::inject_target_hidden(
    const at::Tensor &input, const at::Tensor &positions) const {
  if (!dspark_cache_ || input.dim() != 2 ||
      input.size(1) != config_->hidden_size || positions.dim() != 1 ||
      positions.size(0) != input.size(0) ||
      input.scalar_type() != at::kBFloat16 || !input.is_cuda()) {
    throw std::invalid_argument("invalid DSpark target-hidden injection");
  }
  if (state_.capacity <= 0) {
    throw std::logic_error("DSpark cache capacity is not reserved");
  }
  const DeepseekV4CacheLayout &layout =
      DeepseekV4CacheLayout::packaged_defaults();
  const std::int64_t page_size = layout.page_size;
  const std::int64_t page_bytes = layout.kv_bytes_per_page_padded;
  if (!state_.swa_cache.defined()) {
    const std::int64_t pages =
        (config_->sliding_window + page_size - 1) / page_size;
    state_.swa_cache =
        at::zeros({pages, page_bytes}, input.options().dtype(at::kByte));
  }
  const std::int64_t retained =
      std::min<std::int64_t>(input.size(0), config_->sliding_window);
  const at::Tensor retained_input =
      input.narrow(0, input.size(0) - retained, retained).contiguous();
  const at::Tensor retained_positions =
      positions.narrow(0, positions.size(0) - retained, retained).contiguous();
  at::Tensor kv = wkv_->forward(retained_input);
  at::Tensor locations =
      at::remainder(retained_positions, page_size).to(at::kInt);
  ops_->kv_norm_rope_store(kv, *kv_norm_weight_, freqs_real_,
                           retained_positions, locations, state_.swa_cache,
                           config_->rms_norm_eps);
  state_.sequence_length = positions.max().item<std::int64_t>() + 1;
}

void DeepseekV4MqaAttention::inject_target_hidden(
    const at::Tensor &input, const at::Tensor &positions,
    DeepseekV4TokenToKvPool &cache,
    const DeepseekV4RequestAllocation &request) const {
  if (!dspark_cache_ || !cache.active(request) || input.dim() != 2 ||
      input.size(1) != config_->hidden_size || positions.dim() != 1 ||
      positions.size(0) != input.size(0) ||
      input.scalar_type() != at::kBFloat16 || !input.is_cuda()) {
    throw std::invalid_argument(
        "invalid pooled DSpark target-hidden injection");
  }
  at::Tensor kv = wkv_->forward(input.contiguous());
  at::Tensor locations = cache.swa_locations(request, positions);
  ops_->kv_norm_rope_store(kv, *kv_norm_weight_, freqs_real_, positions,
                           locations, cache.dspark_swa_buffer(layer_id_),
                           config_->rms_norm_eps);
}

void DeepseekV4MqaAttention::inject_target_hidden_graph(
    const at::Tensor &input, const at::Tensor &positions,
    const at::Tensor &commit_lens) const {
  if (!dspark_cache_ || input.dim() != 2 ||
      input.size(1) != config_->hidden_size || positions.dim() != 1 ||
      positions.size(0) != input.size(0) ||
      input.scalar_type() != at::kBFloat16 || !input.is_cuda() ||
      commit_lens.dim() != 1 || commit_lens.numel() != 1 ||
      !commit_lens.is_cuda()) {
    throw std::invalid_argument("invalid graph DSpark target-hidden injection");
  }
  if (state_.capacity <= 0 || !state_.swa_cache.defined()) {
    throw std::logic_error("DSpark graph cache is not initialized");
  }
  const std::int64_t page_size =
      DeepseekV4CacheLayout::packaged_defaults().page_size;
  at::Tensor kv = wkv_->forward(input);
  at::Tensor columns =
      at::arange(input.size(0), positions.options().dtype(at::kInt));
  at::Tensor committed = columns.lt(commit_lens.to(at::kInt).view({1}));
  at::Tensor locations = at::where(
      committed, at::remainder(positions, page_size).to(at::kInt),
      at::full({input.size(0)}, -1, positions.options().dtype(at::kInt)));
  ops_->kv_norm_rope_store(kv, *kv_norm_weight_, freqs_real_, positions,
                           locations, state_.swa_cache, config_->rms_norm_eps);
}

void DeepseekV4MqaAttention::inject_target_hidden_graph(
    const at::Tensor &input, const DSV4AttnMetadata &metadata,
    const at::Tensor &commit_lens, DeepseekV4TokenToKvPool &cache,
    const std::vector<DeepseekV4RequestAllocation> &requests) const {
  if (!dspark_cache_ || input.dim() != 2 ||
      input.size(0) != metadata.graph_bucket ||
      input.size(1) != config_->hidden_size || commit_lens.dim() != 1 ||
      commit_lens.numel() != metadata.batch_size ||
      requests.size() != static_cast<std::size_t>(metadata.batch_size)) {
    throw std::invalid_argument(
        "invalid pooled graph DSpark target-hidden injection");
  }
  for (const auto &request : requests) {
    if (!cache.active(request)) {
      throw std::invalid_argument("inactive pooled DSpark request");
    }
  }
  inject_target_kv_graph(wkv_->forward(input.contiguous()), metadata,
                         commit_lens, cache, requests);
}

void DeepseekV4MqaAttention::inject_target_kv_graph(
    const at::Tensor &kv, const DSV4AttnMetadata &metadata,
    const at::Tensor &commit_lens, DeepseekV4TokenToKvPool &cache,
    const std::vector<DeepseekV4RequestAllocation> &requests) const {
  if (!dspark_cache_ || kv.dim() != 2 || kv.size(0) != metadata.graph_bucket ||
      kv.size(1) != config_->head_dim || kv.scalar_type() != at::kBFloat16 ||
      !kv.is_cuda() || commit_lens.dim() != 1 ||
      commit_lens.numel() != metadata.batch_size ||
      requests.size() != static_cast<std::size_t>(metadata.batch_size)) {
    throw std::invalid_argument(
        "invalid pooled graph DSpark target-KV injection");
  }
  for (const auto &request : requests) {
    if (!cache.active(request)) {
      throw std::invalid_argument("inactive pooled DSpark request");
    }
  }
  at::Tensor within = at::remainder(
      at::arange(metadata.graph_bucket,
                 metadata.positions_causal.options().dtype(at::kInt)),
      metadata.block_size);
  at::Tensor committed = within.lt(
      commit_lens.to(at::kInt).repeat_interleave(metadata.block_size));
  at::Tensor locations =
      at::where(committed, metadata.swa_out_cache_loc,
                at::full_like(metadata.swa_out_cache_loc, -1));
  ops_->kv_norm_rope_store(
      kv, *kv_norm_weight_, freqs_real_, metadata.positions_causal, locations,
      cache.dspark_swa_buffer(layer_id_), config_->rms_norm_eps);
}

void DeepseekV4MqaAttention::truncate_single_request_cache(
    std::int64_t sequence_length) const {
  if (!dspark_cache_ || sequence_length < 0 ||
      sequence_length > state_.sequence_length) {
    throw std::invalid_argument("invalid DSpark cache truncation");
  }
  state_.sequence_length = sequence_length;
}

void DeepseekV4MqaAttention::set_single_request_cache_length(
    std::int64_t sequence_length) const {
  if (!dspark_cache_ || sequence_length < 0 ||
      sequence_length > state_.capacity) {
    throw std::invalid_argument("invalid DSpark cache committed length");
  }
  state_.sequence_length = sequence_length;
}

at::Tensor
DeepseekV4MqaAttention::forward_decode(const at::Tensor &input,
                                       const at::Tensor &positions) const {
  return forward_decode_impl(input, positions, nullptr, nullptr);
}

at::Tensor DeepseekV4MqaAttention::forward_decode(
    const at::Tensor &input, const at::Tensor &positions,
    DeepseekV4TokenToKvPool &cache,
    const DeepseekV4RequestAllocation &request) const {
  return forward_decode_impl(input, positions, &cache, &request);
}

at::Tensor DeepseekV4MqaAttention::forward_verify(
    const at::Tensor &input, const DSV4AttnMetadata &metadata,
    DeepseekV4TokenToKvPool &cache,
    const DeepseekV4RequestAllocation &request) const {
  if (dspark_cache_) {
    throw std::logic_error("DSpark attention cannot run target verification");
  }
  std::vector<DeepseekV4RequestAllocation> requests{request};
  return forward_block_impl(input, metadata, &cache, &requests);
}

at::Tensor DeepseekV4MqaAttention::forward_verify(
    const at::Tensor &input, const DSV4AttnMetadata &metadata,
    DeepseekV4TokenToKvPool &cache,
    const std::vector<DeepseekV4RequestAllocation> &requests) const {
  if (dspark_cache_) {
    throw std::logic_error("DSpark attention cannot run target verification");
  }
  return forward_block_impl(input, metadata, &cache, &requests);
}

at::Tensor DeepseekV4MqaAttention::forward_dspark_block(
    const at::Tensor &input, const DSV4AttnMetadata &metadata) const {
  if (!dspark_cache_) {
    throw std::logic_error("target attention cannot run a DSpark block");
  }
  return forward_block_impl(input, metadata, nullptr, nullptr);
}

at::Tensor DeepseekV4MqaAttention::forward_dspark_block(
    const at::Tensor &input, const DSV4AttnMetadata &metadata,
    DeepseekV4TokenToKvPool &cache,
    const std::vector<DeepseekV4RequestAllocation> &requests) const {
  if (!dspark_cache_) {
    throw std::logic_error("target attention cannot run a DSpark block");
  }
  return forward_block_impl(input, metadata, &cache, &requests);
}

at::Tensor DeepseekV4MqaAttention::forward_decode_impl(
    const at::Tensor &input, const at::Tensor &positions,
    DeepseekV4TokenToKvPool *cache,
    const DeepseekV4RequestAllocation *request) const {
  constexpr std::int64_t kDecodeHeads = 64;
  const bool pooled = cache != nullptr;
  const DeepseekV4CacheLayout &layout =
      pooled ? cache->layout() : DeepseekV4CacheLayout::packaged_defaults();
  const std::int64_t page_size = layout.page_size;
  const std::int64_t token_bytes = layout.kv_token_bytes();
  const std::int64_t pooled_length =
      pooled && request != nullptr && cache->active(*request)
          ? cache->sequence_length(*request)
          : 0;
  if (input.size(0) != 1 || positions.numel() != 1 ||
      (pooled ? pooled_length <= 1
              : (state_.sequence_length <= 0 || !state_.swa_cache.defined()))) {
    throw std::invalid_argument(
        "DeepSeek decode requires one token after an initialized prefill");
  }
  const std::int64_t sequence_length =
      pooled ? pooled_length : state_.sequence_length + 1;
  const std::int64_t previous_length = sequence_length - 1;
  if (sequence_length >
      (pooled ? cache->max_context_length() : state_.capacity)) {
    throw std::runtime_error("DeepSeek single-request cache capacity exceeded");
  }

  DeepseekV4MqaPrepared prepared = prepare(input, positions, false, false);
  at::Tensor swa_cache =
      pooled ? (dspark_cache_ ? cache->dspark_swa_buffer(layer_id_)
                              : cache->swa_buffer(layer_id_))
             : state_.swa_cache;
  at::Tensor write_location = pooled
                                  ? cache->swa_locations(*request, positions)
                                  : at::full({1}, previous_length % page_size,
                                             input.options().dtype(at::kInt));
  ops_->kv_norm_rope_store(prepared.kv_raw, *kv_norm_weight_, freqs_real_,
                           positions, write_location, swa_cache,
                           config_->rms_norm_eps);

  at::Tensor extra_cache;
  at::Tensor extra_indices;
  at::Tensor extra_lengths;
  std::int64_t compressed_length = 0;
  if (compress_ratio_ != 0) {
    at::Tensor score_input =
        ops_->linear_bf16_fp32(input, compressor_wkv_gate_);
    at::Tensor sequence_lengths =
        at::full({1}, sequence_length, input.options().dtype(at::kLong));
    at::Tensor compressor_state = pooled
                                      ? cache->attention_state_pool(layer_id_)
                                      : state_.compressor_state;
    DeepseekCompressDecodeResult compressed;
    if (pooled) {
      at::Tensor request_indices = at::full({1}, request->request.slot,
                                            input.options().dtype(at::kLong));
      compressed = ops_->compress_decode_paged(
          score_input, compressor_ape_, compressor_state, request_indices,
          cache->request_pool().req_to_token(), sequence_lengths,
          config_->head_dim, compress_ratio_, cache->layout().swa_page_size,
          compress_ratio_ == 4 ? cache->layout().c4_state_ring_size
                               : cache->layout().c128_state_ring_size,
          cache->full_to_swa_index_mapping(), false);
    } else {
      compressed = ops_->compress_decode_contiguous(
          score_input, compressor_ape_, compressor_state, sequence_lengths,
          config_->head_dim, compress_ratio_);
    }
    at::Tensor compressed_location =
        pooled ? at::full({1},
                          cache->compressed_location(
                              *request, sequence_length - 1, compress_ratio_),
                          input.options().dtype(at::kLong))
               : at::full({1}, (sequence_length - 1) / compress_ratio_,
                          input.options().dtype(at::kLong));
    at::Tensor compressed_cache =
        pooled ? cache->compressed_buffer(layer_id_) : state_.compressed_cache;
    ops_->compress_norm_rope_store(compressed.compressed, compressed.plan,
                                   compressor_norm_weight_, freqs_real_,
                                   compressed_location, compressed_cache,
                                   page_size / compress_ratio_, compress_ratio_,
                                   config_->rms_norm_eps, true);
    compressed_length = sequence_length / compress_ratio_;
    extra_cache = compressed_cache
                      .narrow(1, 0, (page_size / compress_ratio_) * token_bytes)
                      .view({compressed_cache.size(0),
                             page_size / compress_ratio_, 1, token_bytes});

    if (compress_ratio_ == 4) {
      at::Tensor index_score_input =
          ops_->linear_bf16_fp32(input, indexer_compressor_wkv_gate_);
      DeepseekCompressDecodeResult index_compressed;
      at::Tensor indexer_state = pooled ? cache->indexer_state_pool(layer_id_)
                                        : state_.index_compressor_state;
      if (pooled) {
        at::Tensor request_indices = at::full({1}, request->request.slot,
                                              input.options().dtype(at::kLong));
        index_compressed = ops_->compress_decode_paged(
            index_score_input, indexer_compressor_ape_, indexer_state,
            request_indices, cache->request_pool().req_to_token(),
            sequence_lengths, 128, 4, cache->layout().swa_page_size,
            cache->layout().c4_state_ring_size,
            cache->full_to_swa_index_mapping(), false);
      } else {
        index_compressed = ops_->compress_decode_contiguous(
            index_score_input, indexer_compressor_ape_, indexer_state,
            sequence_lengths, 128, 4);
      }
      at::Tensor index_cache =
          pooled ? cache->indexer_buffer(layer_id_) : state_.index_cache;
      ops_->compress_norm_rope_store(
          index_compressed.compressed, index_compressed.plan,
          indexer_compressor_norm_weight_, freqs_real_, compressed_location,
          index_cache, 64, 4, config_->rms_norm_eps, true);

      at::Tensor index_keys_fp8;
      at::Tensor index_key_scale;
      if (!pooled) {
        index_keys_fp8 = state_.index_keys_fp8;
        index_key_scale = state_.index_key_scale;
      }
      if (!pooled && sequence_length % 4 == 0) {
        const std::int64_t slot = compressed_length - 1;
        const std::int64_t physical = slot;
        const std::int64_t page = physical / 64;
        const std::int64_t offset = physical % 64;
        at::Tensor packed = index_cache.select(0, page);
        index_keys_fp8.select(0, slot).copy_(
            packed
                .narrow(0, offset * config_->index_head_dim,
                        config_->index_head_dim)
                .view(at::kFloat8_e4m3fn));
        index_key_scale.select(0, slot).copy_(
            packed.narrow(0, 64 * config_->index_head_dim + offset * 4, 4)
                .view(at::kFloat)
                .squeeze(0));
      }

      at::Tensor index_query =
          indexer_wq_b_->forward(prepared.q_lora)
              .view({1, config_->index_n_heads, config_->index_head_dim})
              .contiguous();
      DeepseekIndexerQuery quantized_query =
          ops_->q_indexer_rope_hadamard_quant(
              index_query, indexer_weights_proj_->forward(input).contiguous(),
              1.0 / std::sqrt(static_cast<double>(config_->index_head_dim *
                                                  config_->index_n_heads)),
              freqs_real_, positions);
      at::Tensor key_end =
          at::full({1}, compressed_length, input.options().dtype(at::kInt));
      at::Tensor page_table =
          pooled
              ? cache->compressed_page_table(*request)
              : at::arange(index_cache.size(0), input.options().dtype(at::kInt))
                    .unsqueeze(0)
                    .contiguous();
      at::Tensor score;
      if (pooled) {
        at::Tensor context_lengths = key_end.unsqueeze(1).contiguous();
        score = deep_gemm_->fp8_paged_mqa_logits(
            quantized_query.query_fp8.unsqueeze(1), index_cache,
            quantized_query.weights.squeeze(-1).to(at::kFloat).contiguous(),
            context_lengths, page_table,
            ops_->paged_mqa_metadata(context_lengths), page_table.size(1) * 64);
      } else {
        const std::int64_t max_index_length = index_keys_fp8.size(0);
        at::Tensor key_start = at::zeros({1}, input.options().dtype(at::kInt));
        score = deep_gemm_->fp8_mqa_logits(
            quantized_query.query_fp8, index_keys_fp8, index_key_scale,
            quantized_query.weights.squeeze(-1).to(at::kFloat).contiguous(),
            key_start, key_end, max_index_length);
        if (compressed_length < max_index_length) {
          score
              .narrow(1, compressed_length,
                      max_index_length - compressed_length)
              .fill_(-std::numeric_limits<float>::infinity());
        }
      }
      // Decode/verify select with topk_transform_paged_v2 driven by
      // plan_topk_v2(c4_seq_lens); prefill runs the same kernel with raw
      // output (DUAL_OUTPUT).  The plan and the kernel both take the RAW
      // compressed length; the plan buffer is reused across steps.
      if (!state_.topk_v2_metadata.defined() ||
          state_.topk_v2_metadata.device() != key_end.device()) {
        state_.topk_v2_metadata = at::empty({2, 2}, key_end.options());
      }
      ops_->plan_topk_v2(key_end, state_.topk_v2_metadata);
      at::Tensor selected = ops_->topk_transform_c4_v2(
          score, key_end, page_table, state_.topk_v2_metadata, 64);
      if (std::getenv("QVAC_GRID_DEEPSEEK_VERIFY_TOPK_V2")) {
        verify_topk_v2_against_v1(*ops_, score, key_end, page_table, selected,
                                  64);
      }
      extra_indices = selected.unsqueeze(1);
      // FlashMLA sparse decode must see at least one extra block even when
      // nothing is compressed yet. The 512-wide v2 output is all -1 for a
      // zero raw length, so the single scheduled block is fully masked.
      extra_lengths =
          at::full({1},
                   std::max<std::int64_t>(
                       1, std::min<std::int64_t>(compressed_length,
                                                 config_->index_topk)),
                   input.options().dtype(at::kInt));
    } else {
      const std::int64_t width =
          std::max<std::int64_t>(64, ((compressed_length + 63) / 64) * 64);
      extra_indices =
          at::full({1, 1, width}, -1, input.options().dtype(at::kInt));
      if (compressed_length > 0) {
        at::Tensor sequential =
            at::arange(compressed_length, input.options().dtype(at::kInt));
        extra_indices.view({-1})
            .narrow(0, 0, compressed_length)
            .copy_(sequential);
      }
      // c128_topk_lengths_clamp1 = max(raw, 1); the >= 64 columns of -1
      // above keep the clamped block fully masked.
      extra_lengths =
          at::full({1}, std::max<std::int64_t>(1, compressed_length),
                   input.options().dtype(at::kInt));
    }
  }

  const std::int64_t swa_length =
      std::min<std::int64_t>(sequence_length, config_->sliding_window);
  const std::int64_t swa_width = ((swa_length + 63) / 64) * 64;
  at::Tensor swa_indices =
      at::full({1, 1, swa_width}, -1, input.options().dtype(at::kInt));
  at::Tensor swa_logical_positions =
      at::arange(sequence_length - swa_length, sequence_length,
                 input.options().dtype(at::kLong));
  swa_indices.view({-1})
      .narrow(0, 0, swa_length)
      .copy_(
          pooled
              ? cache->swa_locations(*request, swa_logical_positions)
              : at::remainder(swa_logical_positions, page_size).to(at::kInt));
  at::Tensor swa_lengths =
      at::full({1}, swa_length, input.options().dtype(at::kInt));
  at::Tensor query =
      at::zeros({1, 1, kDecodeHeads, config_->head_dim}, prepared.q.options());
  query.select(1, 0).narrow(1, 0, local_heads_).copy_(prepared.q);
  at::Tensor sink = at::zeros({kDecodeHeads}, attention_sink_.options());
  sink.narrow(0, 0, local_heads_).copy_(attention_sink_);
  at::Tensor swa_cache_view =
      swa_cache.narrow(1, 0, page_size * token_bytes)
          .view({swa_cache.size(0), page_size, 1, token_bytes});
  // The FlashMLA split plan is recomputed on every forward; a plan
  // cached from an earlier step (or an earlier request on this layer) is
  // only valid for that step's sequence length.
  FlashMlaSparseDecodeResult attention = sparse_decode(
      query, swa_cache_view, swa_indices, swa_lengths, sink, at::Tensor{},
      at::Tensor{}, extra_cache, extra_indices, extra_lengths,
      config_->head_dim,
      1.0 / std::sqrt(static_cast<double>(config_->head_dim)));
  state_.flashmla_scheduler_metadata = at::Tensor{};
  state_.flashmla_num_splits = at::Tensor{};
  if (!pooled)
    state_.sequence_length = sequence_length;
  return project_attention_output(
      attention.output.squeeze(1).narrow(1, 0, local_heads_), positions);
}

at::Tensor DeepseekV4MqaAttention::forward_block_impl(
    const at::Tensor &input, const DSV4AttnMetadata &metadata,
    DeepseekV4TokenToKvPool *cache,
    const std::vector<DeepseekV4RequestAllocation> *requests) const {
  constexpr std::int64_t kDecodeHeads = 64;
  const bool pooled = cache != nullptr;
  const DeepseekV4CacheLayout &layout =
      pooled ? cache->layout() : DeepseekV4CacheLayout::packaged_defaults();
  const std::int64_t page_size = layout.page_size;
  const std::int64_t token_bytes = layout.kv_token_bytes();
  const std::int64_t tokens = input.size(0);
  if (tokens <= 0 || tokens != metadata.graph_bucket ||
      metadata.positions_causal.numel() != tokens ||
      metadata.seq_lens_causal.numel() != tokens ||
      (pooled &&
       (requests == nullptr || requests->empty() ||
        requests->size() != static_cast<std::size_t>(metadata.batch_size) ||
        std::any_of(
            requests->begin(), requests->end(),
            [&](const auto &request) { return !cache->active(request); }))) ||
      (!pooled && (!dspark_cache_ || !state_.swa_cache.defined()))) {
    throw std::invalid_argument("invalid DSV4 block attention input");
  }
  const at::Tensor positions = metadata.positions_causal;
  at::Tensor swa_cache =
      pooled ? (dspark_cache_ ? cache->dspark_swa_buffer(layer_id_)
                              : cache->swa_buffer(layer_id_))
             : state_.swa_cache;
  at::Tensor write_location =
      pooled ? metadata.swa_out_cache_loc
             : at::remainder(positions, page_size).to(at::kInt);
  at::Tensor q_lora;
  at::Tensor q;
  at::Tensor query =
      at::empty({tokens, 1, kDecodeHeads, config_->head_dim}, input.options());
  at::Tensor q_out = query.select(1, 0).narrow(1, 0, local_heads_);
  at::Tensor extra_cache;
  at::Tensor extra_indices;
  at::Tensor extra_lengths;

  const auto main_stream = c10::cuda::getCurrentCUDAStream(device_index_);
  const bool overlap = stream_policy_.allows(metadata.forward_mode, tokens) &&
                       get_is_capture_mode();
  at::Tensor qkv_a;
  const auto run_qkv_a = [&] { qkv_a = wqkv_a_->forward(input); };
  const std::int64_t q_lora_width = q_norm_weight_->numel();

  const auto run_q_a = [&] {
    q_lora = rms_norm(qkv_a.narrow(1, 0, q_lora_width), *q_norm_weight_);
  };
  const auto run_q_b = [&] {
    at::Tensor q_raw =
        wq_b_->forward(q_lora).view({tokens, local_heads_, config_->head_dim});
    ops_->q_norm_rope_out(q_raw.contiguous(), q_out, freqs_real_, positions,
                          config_->rms_norm_eps);
    q = q_out;
  };
  const auto run_kv = [&] {
    at::Tensor kv_raw = qkv_a.narrow(1, q_lora_width, config_->head_dim);
    ops_->kv_norm_rope_store(kv_raw, *kv_norm_weight_, freqs_real_, positions,
                             write_location, swa_cache, config_->rms_norm_eps);
  };
  const auto run_compressor = [&] {
    if (compress_ratio_ == 0)
      return;
    at::Tensor score_input =
        ops_->linear_bf16_fp32(input, compressor_wkv_gate_);
    DeepseekCompressDecodeResult compressed;
    if (metadata.forward_mode == ForwardMode::DECODE) {
      compressed = ops_->compress_decode_paged(
          score_input, compressor_ape_, cache->attention_state_pool(layer_id_),
          compress_ratio_ == 4 ? metadata.c4_decode_compress_metadata
                               : metadata.c128_decode_compress_metadata,
          config_->head_dim, compress_ratio_);
    } else {
      auto result = ops_->compress_prefill_paged(
          score_input, compressor_ape_, cache->attention_state_pool(layer_id_),
          compress_ratio_ == 4 ? metadata.c4_verify_compress_metadata
                               : metadata.c128_verify_compress_metadata,
          config_->head_dim, compress_ratio_);
      compressed = {std::move(result.compressed), std::move(result.plan)};
    }
    const at::Tensor &compressed_location =
        compress_ratio_ == 4 ? metadata.c4_out_loc : metadata.c128_out_loc;
    at::Tensor compressed_cache = cache->compressed_buffer(layer_id_);
    ops_->compress_norm_rope_store(compressed.compressed, compressed.plan,
                                   compressor_norm_weight_, freqs_real_,
                                   compressed_location, compressed_cache,
                                   page_size / compress_ratio_, compress_ratio_,
                                   config_->rms_norm_eps, metadata.forward_mode == ForwardMode::DECODE);
    extra_cache = compressed_cache
                      .narrow(1, 0, (page_size / compress_ratio_) * token_bytes)
                      .view({compressed_cache.size(0),
                             page_size / compress_ratio_, 1, token_bytes});
  };
  const auto run_indexer = [&] {
    if (compress_ratio_ == 4) {
      at::Tensor index_cache = cache->indexer_buffer(layer_id_);
      at::Tensor index_weights;
      DeepseekIndexerQuery quantized_query;
      const auto compress_index = [&] {
        at::Tensor index_score_input =
            ops_->linear_bf16_fp32(input, indexer_compressor_wkv_gate_);
        DeepseekCompressDecodeResult index_compressed;
        if (metadata.forward_mode == ForwardMode::DECODE) {
          index_compressed = ops_->compress_decode_paged(
              index_score_input, indexer_compressor_ape_,
              cache->indexer_state_pool(layer_id_),
              metadata.c4_decode_compress_metadata, 128, 4);
        } else {
          auto result = ops_->compress_prefill_paged(
              index_score_input, indexer_compressor_ape_,
              cache->indexer_state_pool(layer_id_),
              metadata.c4_verify_compress_metadata, 128, 4);
          index_compressed = {std::move(result.compressed), std::move(result.plan)};
        }
        ops_->compress_norm_rope_store(
            index_compressed.compressed, index_compressed.plan,
            indexer_compressor_norm_weight_, freqs_real_, metadata.c4_out_loc,
            index_cache, 64, 4, config_->rms_norm_eps, metadata.forward_mode == ForwardMode::DECODE);
      };
      const auto project_weights = [&] {
        index_weights = indexer_weights_proj_->forward(input).contiguous();
      };
      const auto project_query = [&] {
        at::Tensor index_query =
            indexer_wq_b_->forward(q_lora)
                .view({tokens, config_->index_n_heads, config_->index_head_dim})
                .contiguous();
        quantized_query =
            ops_->q_indexer_rope_hadamard_quant(
                index_query, index_weights,
                1.0 / std::sqrt(static_cast<double>(config_->index_head_dim *
                                                    config_->index_n_heads)),
                freqs_real_, positions);
      };
      if (overlap) {
        // Multi-stream indexer prepare: the compressor needs only x. Query
        // projection waits for Q-A and projected weights.
        const auto index_stream = c10::cuda::getCurrentCUDAStream(device_index_);
        const auto query_stream = deepseek_v4_alt_stream(device_index_, 3);
        const auto weights_stream = deepseek_v4_alt_stream(device_index_, 4);
        check_deepseek_cuda(cudaEventRecord(indexer_ready_, index_stream.stream()),
                            "cudaEventRecord(DeepSeek indexer fork)");
        for (const auto &stream : {query_stream, weights_stream}) {
          check_deepseek_cuda(
              cudaStreamWaitEvent(stream.stream(), indexer_ready_, 0),
              "cudaStreamWaitEvent(DeepSeek indexer fork)");
        }
        compress_index();
        {
          c10::cuda::CUDAStreamGuard guard(weights_stream);
          project_weights();
          check_deepseek_cuda(
              cudaEventRecord(indexer_weights_ready_, weights_stream.stream()),
              "cudaEventRecord(DeepSeek indexer weights)");
        }
        {
          c10::cuda::CUDAStreamGuard guard(query_stream);
          for (cudaEvent_t event : {q_lora_ready_, indexer_weights_ready_}) {
            check_deepseek_cuda(cudaStreamWaitEvent(query_stream.stream(), event, 0),
                                "cudaStreamWaitEvent(DeepSeek indexer query)");
          }
          project_query();
          check_deepseek_cuda(
              cudaEventRecord(indexer_query_done_, query_stream.stream()),
              "cudaEventRecord(DeepSeek indexer query)");
        }
        check_deepseek_cuda(
            cudaStreamWaitEvent(index_stream.stream(), indexer_query_done_, 0),
            "cudaStreamWaitEvent(DeepSeek indexer join)");
      } else {
        project_weights();
        project_query();
        compress_index();
      }
      if (!metadata.c4_paged_mqa_metadata.defined()) {
        throw std::runtime_error(
            "missing paged-MQA scheduling metadata");
      }
      at::Tensor score = deep_gemm_->fp8_paged_mqa_logits(
          quantized_query.query_fp8.unsqueeze(1), index_cache,
          quantized_query.weights.squeeze(-1).to(at::kFloat).contiguous(),
          metadata.c4_topk_lengths_raw.unsqueeze(1).contiguous(),
          metadata.page_table, metadata.c4_paged_mqa_metadata,
          metadata.page_table.size(1) * 64);
      if (!metadata.c4_topk_v2_metadata.defined()) {
        throw std::runtime_error(
            "missing Top-K v2 scheduling metadata");
      }
      extra_indices =
          ops_->topk_transform_c4_v2(score, metadata.c4_topk_lengths_raw,
                                     metadata.page_table,
                                     metadata.c4_topk_v2_metadata, 64)
              .unsqueeze(1);
      extra_lengths = metadata.c4_sparse_topk_lengths;
    } else if (compress_ratio_ == 128) {
      extra_indices = metadata.c128_page_indices;
      extra_lengths = metadata.c128_topk_lengths_clamp1;
    }
  };

  if (overlap) {
    const auto kv_stream = deepseek_v4_alt_stream(device_index_, 0);
    const auto compressor_stream = deepseek_v4_alt_stream(device_index_, 1);
    const auto indexer_stream = deepseek_v4_alt_stream(device_index_, 2);
    check_deepseek_cuda(
        cudaEventRecord(multi_stream_ready_, main_stream.stream()),
        "cudaEventRecord(DeepSeek attention fork)");
    for (const auto &stream : {kv_stream, compressor_stream, indexer_stream}) {
      check_deepseek_cuda(
          cudaStreamWaitEvent(stream.stream(), multi_stream_ready_, 0),
          "cudaStreamWaitEvent(DeepSeek attention fork)");
    }
    run_qkv_a();
    check_deepseek_cuda(cudaEventRecord(qkv_a_ready_, main_stream.stream()),
                        "cudaEventRecord(DeepSeek QKV ready)");
    run_q_a();
    check_deepseek_cuda(cudaEventRecord(q_lora_ready_, main_stream.stream()),
                        "cudaEventRecord(DeepSeek Q ready)");
    {
      c10::cuda::CUDAStreamGuard guard(indexer_stream);
      run_indexer();
      check_deepseek_cuda(
          cudaEventRecord(indexer_done_, indexer_stream.stream()),
          "cudaEventRecord(DeepSeek indexer done)");
    }
    {
      c10::cuda::CUDAStreamGuard guard(kv_stream);
      check_deepseek_cuda(
          cudaStreamWaitEvent(kv_stream.stream(), qkv_a_ready_, 0),
          "cudaStreamWaitEvent(DeepSeek KV ready)");
      run_kv();
      check_deepseek_cuda(cudaEventRecord(kv_done_, kv_stream.stream()),
                          "cudaEventRecord(DeepSeek KV done)");
    }
    {
      c10::cuda::CUDAStreamGuard guard(compressor_stream);
      run_compressor();
      check_deepseek_cuda(
          cudaEventRecord(compressor_done_, compressor_stream.stream()),
          "cudaEventRecord(DeepSeek compressor done)");
    }
    run_q_b();
    for (cudaEvent_t event : {kv_done_, compressor_done_, indexer_done_}) {
      check_deepseek_cuda(cudaStreamWaitEvent(main_stream.stream(), event, 0),
                          "cudaStreamWaitEvent(DeepSeek attention join)");
    }
  } else {
    run_qkv_a();
    run_q_a();
    run_q_b();
    run_kv();
    run_compressor();
    run_indexer();
  }
  DeepseekV4MqaPrepared prepared;
  prepared.q_lora = std::move(q_lora);
  prepared.q = std::move(q);

  at::Tensor swa_indices;
  at::Tensor swa_lengths;
  if (pooled) {
    swa_indices = metadata.swa_page_indices;
    swa_lengths = metadata.swa_topk_lengths;
  } else {
    // The single-request DSpark ring: every block row reads the last
    // min(prefix, window) context positions, oldest first, then the whole
    // block (the draft attends to all of its rows).
    constexpr std::int64_t kPageIndexAlignedSize = 64;
    const std::int64_t window = config_->sliding_window;
    const std::int64_t width =
        (window + tokens + kPageIndexAlignedSize - 1) /
        kPageIndexAlignedSize * kPageIndexAlignedSize;
    const at::Tensor prefix =
        metadata.seq_lens_causal.narrow(0, 0, 1).to(at::kLong) - 1;
    const at::Tensor context = at::clamp_max(prefix, window);
    const at::Tensor column = at::arange(width, prefix.options());
    // Context column j holds position prefix - context + j; block column
    // context + i holds position prefix + i: one formula for both.
    const at::Tensor position = prefix - context + column;
    const at::Tensor valid = column.lt(context + tokens);
    swa_indices = at::where(valid, at::remainder(position, page_size),
                            at::full_like(position, -1))
                      .to(at::kInt)
                      .view({1, 1, width})
                      .expand({tokens, 1, width})
                      .contiguous();
    swa_lengths =
        (context + tokens).to(at::kInt).expand({tokens}).contiguous();
  }
  at::Tensor swa_cache_view =
      swa_cache.narrow(1, 0, page_size * token_bytes)
          .view({swa_cache.size(0), page_size, 1, token_bytes});
  const std::int64_t combined_topk =
      swa_indices.size(-1) +
      (extra_indices.defined() ? extra_indices.size(-1) : 0);
  // FlashMLA sparse decode reads the indices in TOPK_BLOCK_SIZE (64)
  // blocks, so index widths are aligned to PAGE_INDEX_ALIGNED_SIZE (64).
  if (combined_topk % 64 != 0) {
    throw std::runtime_error(
        "DSV4 sparse block top-k is not 64-aligned: swa=" +
        std::to_string(swa_indices.size(-1)) + " extra=" +
        std::to_string(extra_indices.defined() ? extra_indices.size(-1) : 0));
  }
  at::Tensor *scheduler_slot = nullptr;
  at::Tensor *splits_slot = nullptr;
  if (compress_ratio_ == 0) {
    scheduler_slot = &metadata.c1_flashmla_scheduler_metadata;
    splits_slot = &metadata.c1_flashmla_num_splits;
  } else if (compress_ratio_ == 4) {
    scheduler_slot = &metadata.c4_flashmla_scheduler_metadata;
    splits_slot = &metadata.c4_flashmla_num_splits;
  } else {
    scheduler_slot = &metadata.c128_flashmla_scheduler_metadata;
    splits_slot = &metadata.c128_flashmla_num_splits;
  }
  at::Tensor scheduler_metadata = *scheduler_slot;
  at::Tensor num_splits = *splits_slot;
  if (num_splits.defined() && num_splits.numel() != tokens + 1) {
    scheduler_metadata = at::Tensor{};
    num_splits = at::Tensor{};
  }
  FlashMlaSparseDecodeResult attention = sparse_decode(
      query, swa_cache_view, swa_indices, swa_lengths, attention_sink_padded_,
      scheduler_metadata, num_splits, extra_cache, extra_indices, extra_lengths,
      config_->head_dim,
      1.0 / std::sqrt(static_cast<double>(config_->head_dim)), metadata.forward_mode);
  *scheduler_slot = attention.scheduler_metadata;
  *splits_slot = attention.num_splits;
  return project_attention_output(
      attention.output.squeeze(1).narrow(1, 0, local_heads_), positions);
}

std::vector<at::Tensor> DeepseekV4MqaAttention::sparse_prefill(
    const at::Tensor& query, const at::Tensor& kv, const at::Tensor& indices,
    double scale, std::int64_t value_dim, const at::Tensor& sink,
    const at::Tensor& lengths) const {
  DSV4AttentionArgs args;
  args.kernels = flash_mla_;
  args.indices = indices;
  args.lengths = lengths;
  args.sink = sink;
  ForwardBatch batch;
  batch.forward_mode = ForwardMode::EXTEND;
  RadixAttention layer(local_heads_, config_->head_dim, scale, 1, layer_id_, value_dim);
  // Standalone component tests have no ModelRunner, but use the same backend.
  DeepseekV4AttnBackend component_backend;
  std::optional<ForwardContextScope> context;
  if (!has_forward_context()) context.emplace(ForwardContext{component_backend});
  args.kv = kv;
  // Preserve FlashMLA's statistics and their lifetime through the caller,
  // just as the direct kernel result did before backend dispatch.
  std::vector<at::Tensor> result;
  args.prefill_result = &result;
  (void)layer.forward(query, {}, {}, batch, true, &args);
  return result;
}

FlashMlaSparseDecodeResult DeepseekV4MqaAttention::sparse_decode(
    const at::Tensor& query, const at::Tensor& cache, const at::Tensor& indices,
    const at::Tensor& lengths, const at::Tensor& sink,
    const at::Tensor& scheduler, const at::Tensor& splits,
    const at::Tensor& extra_cache, const at::Tensor& extra_indices,
    const at::Tensor& extra_lengths, std::int64_t value_dim, double scale,
    ForwardMode mode) const {
  FlashMlaSparseDecodeResult result;
  result.scheduler_metadata = scheduler;
  result.num_splits = splits;
  DSV4AttentionArgs args;
  args.kernels = flash_mla_;
  args.indices = indices;
  args.lengths = lengths;
  args.sink = sink;
  args.extra_cache = extra_cache;
  args.extra_indices = extra_indices;
  args.extra_lengths = extra_lengths;
  args.paged = true;
  args.scheduler = &result.scheduler_metadata;
  args.splits = &result.num_splits;
  args.logsumexp = &result.logsumexp;
  ForwardBatch batch;
  batch.forward_mode = mode;
  RadixAttention layer(local_heads_, config_->head_dim, scale, 1, layer_id_, value_dim);
  DeepseekV4AttnBackend component_backend;
  std::optional<ForwardContextScope> context;
  if (!has_forward_context()) context.emplace(ForwardContext{component_backend});
  args.kv = cache;
  result.output = layer.forward(query, {}, {}, batch, true, &args);
  return result;
}

at::Tensor DeepseekV4MqaAttention::project_attention_output(
    at::Tensor output, const at::Tensor &positions) const {
  const auto dump_prefix = "model.layers." + std::to_string(layer_id_) + ".self_attn.";
  debug_tensor_dump(dump_prefix + "attention_output", output);
  if (debug_tensor_dump_enabled()) {
    debug_tensor_dump(dump_prefix + "rope_frequencies",
                      freqs_real_.index_select(0, positions.to(at::kLong)));
    debug_tensor_dump(dump_prefix + "rope_positions", positions);
  }
  const std::int64_t tokens = output.size(0);
  ops_->rope_inplace(
      output.narrow(2, config_->head_dim - config_->qk_rope_head_dim,
                    config_->qk_rope_head_dim),
      freqs_real_, positions, true);
  debug_tensor_dump(dump_prefix + "inverse_rope", output);

  const std::int64_t local_groups =
      config_->o_groups * local_heads_ / config_->num_attention_heads;
  const std::int64_t group_input =
      local_heads_ * config_->head_dim / local_groups;
  const std::int64_t rows_per_group = config_->o_lora_rank;
  if (wo_a_weight_->sizes() !=
          at::IntArrayRef({local_groups * rows_per_group, group_input}) ||
      (wo_a_weight_->scalar_type() != at::kBFloat16 &&
       (wo_a_scale_ == nullptr ||
        wo_a_scale_->sizes() !=
            at::IntArrayRef(
                {local_groups * rows_per_group / 128, group_input / 128})))) {
    throw std::runtime_error("invalid grouped wo_a checkpoint ABI");
  }
  output = output.view({tokens, local_groups, group_input});
  if (wo_a_weight_->scalar_type() == at::kBFloat16) {
    // Hopper default: einsum ("tgd,grd->tgr") dispatches the cuBLASLt NVJET
    // batched kernel.
    at::Tensor projected = at::einsum(
        "tgd,grd->tgr",
        {output,
         wo_a_weight_->view({local_groups, rows_per_group, group_input})});
    debug_tensor_dump(dump_prefix + "wo_b.input", projected.flatten(1));
    return wo_b_->forward(projected.flatten(1));
  }
  // The packaged Hopper batched specialization is the decode-tuned variant.
  // Keep the DeepGEMM path for large prefill rows; using the decode
  // specialization there slows 10K-token prefill. Both paths produce
  // byte-identical outputs.
  if (tokens > 128) {
    std::vector<at::Tensor> groups;
    groups.reserve(local_groups);
    for (std::int64_t group = 0; group < local_groups; ++group) {
      at::Tensor group_input_tensor = output.select(1, group).contiguous();
      auto [quantized, scale] = qvac_grid::per_token_group_quant_fp8(ops_->kernels(), group_input_tensor, 128);
      groups.emplace_back(deep_gemm_->fp8_gemm(
          quantized, scale,
          wo_a_weight_->narrow(0, group * rows_per_group, rows_per_group)
              .contiguous(),
          wo_a_scale_
              ->narrow(0, group * rows_per_group / 128, rows_per_group / 128)
              .contiguous()));
    }
    at::Tensor projected = at::stack(groups, 1).flatten(1).contiguous();
    debug_tensor_dump(dump_prefix + "wo_b.input", projected);
    return wo_b_->forward(projected);
  }
  auto [quantized, scale] = qvac_grid::per_token_group_quant_fp8(ops_->kernels(), output.flatten(0, 1), 128);
  at::Tensor projected = deep_gemm_->fp8_einsum_bhr_hdr_bhd(
      quantized.view({tokens, local_groups, group_input}), scale,
      wo_a_weight_->view({local_groups, rows_per_group, group_input}),
      wo_a_scale_->view(
          {local_groups, rows_per_group / 128, group_input / 128}));
  debug_tensor_dump(dump_prefix + "wo_b.input", projected.flatten(1));
  return wo_b_->forward(projected.flatten(1));
}

at::Tensor DeepseekV4MqaAttention::rms_norm(const at::Tensor &input,
                                            const at::Tensor &weight) const {
  return qvac_grid::rms_norm(ops_->kernels(), input, weight, config_->rms_norm_eps);
}

DeepseekIndexerQuery DeepseekV4MqaAttention::prepare_indexer_query(
    const at::Tensor &input, const at::Tensor &q_lora,
    const at::Tensor &positions) const {
  // The indexer computes weights and Q over all packed query rows.
  at::Tensor weights = indexer_weights_proj_->forward(input).contiguous();
  at::Tensor query = indexer_wq_b_->forward(q_lora)
      .view({input.size(0), config_->index_n_heads, config_->index_head_dim})
      .contiguous();
  return ops_->q_indexer_rope_hadamard_quant(
      query, weights,
      1.0 / std::sqrt(static_cast<double>(config_->index_head_dim *
                                          config_->index_n_heads)),
      freqs_real_, positions);
}

DeepseekV4MqaPrepared
DeepseekV4MqaAttention::prepare(const at::Tensor &input,
                                const at::Tensor &positions,
                                bool pad_prefill_query, bool compute_kv) const {
  if (!input.is_cuda() || input.scalar_type() != at::kBFloat16 ||
      input.dim() != 2 || input.size(1) != config_->hidden_size ||
      !input.is_contiguous()) {
    throw std::invalid_argument("invalid DeepSeek MQA input");
  }
  DeepseekV4MqaPrepared result;
  // One fused wqkv_a GEMM, with Q/KV sliced from it; the block/verify path
  // below does the same, so prefill must not use separate wq_a/wkv GEMMs.
  const std::int64_t q_lora_width = q_norm_weight_->numel();
  const at::Tensor qkv_a = wqkv_a_->forward(input);
  const auto dump_prefix = "model.layers." + std::to_string(layer_id_) + ".self_attn.";
  debug_tensor_dump(dump_prefix + "wqkv_a", qkv_a);
  // The Q and KV slices of qkv_a stay strided views (the strided RMSNorm and
  // the fused KV store read the row stride).
  result.q_lora = rms_norm(qkv_a.narrow(1, 0, q_lora_width), *q_norm_weight_);
  debug_tensor_dump(dump_prefix + "q_norm", result.q_lora);
  at::Tensor q_raw =
      wq_b_->forward(result.q_lora)
          .view({input.size(0), local_heads_, config_->head_dim});
  debug_tensor_dump(dump_prefix + "wq_b", q_raw);
  if (pad_prefill_query && local_heads_ < 64) {
    // The packaged Q norm/RoPE operator writes the local heads into a view of
    // the 64-head FlashMLA input.
    at::Tensor padded =
        at::empty({input.size(0), 64, config_->head_dim}, q_raw.options());
    ops_->q_norm_rope_out(q_raw.contiguous(), padded.narrow(1, 0, local_heads_),
                          freqs_real_, positions, config_->rms_norm_eps);
    result.q = std::move(padded);
  } else {
    result.q = ops_->q_norm_rope(q_raw.contiguous(), freqs_real_, positions,
                                 config_->rms_norm_eps);
  }
  // Stage 4 exposes the exact bf16 KV source consumed by the cache backend;
  debug_tensor_dump(dump_prefix + "query", result.q.narrow(1, 0, local_heads_));
  // Stage 5 wires the fused store into request-owned page locations.
  result.kv_raw = qkv_a.narrow(1, q_lora_width, config_->head_dim);
  // The prefill/decode/mixed paths store KV with kv_norm_rope_store from
  // kv_raw and replace kv with the dequantized cache view, so the bf16
  // norm+RoPE below is only materialized for callers that read it directly.
  if (compute_kv) {
    result.kv = rms_norm(result.kv_raw, *kv_norm_weight_);
    at::Tensor kv_rope =
        result.kv
            .narrow(1, config_->head_dim - config_->qk_rope_head_dim,
                    config_->qk_rope_head_dim)
            .unsqueeze(1);
    ops_->rope_inplace(kv_rope, freqs_real_, positions, false);
  }
  return result;
}

} // namespace qvac_grid
