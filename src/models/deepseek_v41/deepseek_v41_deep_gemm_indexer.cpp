#include "qvac_grid/models/deepseek_v41/deepseek_v41_deep_gemm_indexer.h"

#include "qvac_grid/kernels/deep_gemm_aot.h"
#include "qvac_grid/models/deepseek_v4/deepseek_aot_ops.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_low_ratio_indexer.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_low_ratio_metadata.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_stream_pool.h"
#include "qvac_grid/model_executor/multi_device_cuda_graph.h"
#include "qvac_grid/models/deepseek_v41/deepseek_v41_cache_ops.h"
#include "qvac_grid/kernels/tvm_ffi_bridge.h"
#include "qvac_grid/utils/host_tensor.h"

#include <c10/cuda/CUDAGuard.h>
#include <tvm/ffi/function.h>

#include <algorithm>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>

namespace qvac_grid {
namespace {

// Number of KV tokens scored per candidate block.
constexpr std::int64_t kCandidateBlock = 8;
// Limit the dense score scratch space per tile.
constexpr std::int64_t kScoreBudgetBytes = std::int64_t{2} << 30;
// Selection may read up to 64 logits at a time.
constexpr std::int64_t kFlatLogitsWidthAlign = 64;

constexpr std::int64_t kClusterMinVocab = 16384;
constexpr std::int64_t kClusterMaxTopk = 1024;

std::int64_t align_up(std::int64_t a, std::int64_t b) { return (a + b - 1) / b * b; }

std::string module_name(const PackageKernels& kernels, const std::string& id) {
  if (auto module = kernels.find_jit_module(id); !module.empty()) return module;
  throw std::runtime_error("kernel package " + kernels.manifest().manifest_id() +
                           " has no module " + id + ", which the SM100 V4.1 indexer needs");
}

// AnyView points into view; both must outlive the call.
tvm::ffi::AnyView optional_view(std::optional<tvm_bridge::DlView>& holder,
                                std::optional<tvm::ffi::TensorView>& view, const at::Tensor& t) {
  if (!t.defined()) return tvm::ffi::AnyView();
  holder.emplace(t);
  view.emplace(holder->view());
  return tvm::ffi::AnyView(*view);
}

// expand_index_page_table expands KV pages into index-K pages per row.
at::Tensor expand_index_page_table(const at::Tensor& table, std::int64_t page,
                                   std::int64_t ratio, std::int64_t index_page) {
  const auto slots_per_page = page / ratio;
  if (slots_per_page % index_page)
    throw std::invalid_argument("V4.1 index-K page size must divide the compressed page");
  const auto blocks = slots_per_page / index_page;
  if (blocks == 1) return table.to(at::kInt).contiguous();
  auto base = table.to(at::kLong) * blocks;
  auto offsets = at::arange(blocks, base.options());
  return (base.unsqueeze(-1) + offsets).reshape({table.size(0), table.size(1) * blocks})
      .to(at::kInt).contiguous();
}

// Staged through host_tensor: pinned and nonblocking where CC allows, so the
// host does not wait for the stream's queued layers before uploading.
at::Tensor host_ints(const std::vector<std::int64_t>& values, const at::Device& device) {
  return host_tensor(values, at::kLong, device);
}

}  // namespace

DeepseekV41IndexerPolicy deepseek_v41_indexer_policy(const PackageKernels& kernels) {
  DeepseekV41IndexerPolicy policy;
  const auto& files = kernels.manifest().data_files();
  if (std::none_of(files.begin(), files.end(), [](const auto& f) { return f.name == "kernel_dispatch"; }))
    return policy;
  const auto& dispatch = kernels.data("kernel_dispatch").object();
  const auto it = dispatch.find("dsv41_indexer");
  if (it == dispatch.end()) return policy;
  const auto& entry = it->second.object();
  const auto& scoring = entry.at("scoring").string();
  if (scoring != "deep_gemm_fp4")
    throw std::invalid_argument("unsupported package dsv41_indexer scoring: " + scoring);
  policy.deep_gemm = true;
  policy.index_page_size = entry.at("index_page_size").integer();
  // Paged logits take 32, 64 or 128 slots per page and sparse logits need a
  // page stride that is a multiple of 512 bytes (68-byte slots): only 128 fits.
  if (policy.index_page_size != 128)
    throw std::invalid_argument("package dsv41_indexer index_page_size must be 128");
  return policy;
}

DeepseekV41DeepGemmIndexer::DeepseekV41DeepGemmIndexer(
    const PackageKernels& kernels, DeepseekAotOps& ops, const DeepseekV41CacheOps& cache,
    std::int64_t topk, std::int64_t candidate_topk_blocks, std::int64_t candidate_block_size,
    std::int64_t page_size, std::int64_t index_heads)
    : kernels_(&kernels), ops_(&ops), cache_(&cache), topk_(topk),
      topk_blocks_(candidate_topk_blocks), block_size_(candidate_block_size), page_size_(page_size) {
  if (topk_ <= 0 || topk_ > kClusterMaxTopk)
    throw std::invalid_argument("the SM100 V4.1 indexer selects at most 1024 positions");
  if (topk_blocks_ > 0 && (block_size_ != kCandidateBlock || topk_blocks_ % 4 || topk_blocks_ > 4096))
    throw std::invalid_argument("the SM100 V4.1 candidate indexer needs 8-position blocks and a "
                                "multiple of 4 (at most 4096) candidate blocks");
  if (topk_blocks_ > 0 && index_heads != 32)
    throw std::invalid_argument("DeepGEMM's paged sparse MQA logits score 32 index heads only");
  // DeepSelect cluster tiers from the occupancy probe.
  const auto probe = kernels.tvm_function(module_name(kernels, "occupancy_cluster_probe"),
                                          "get_max_active_clusters");
  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(kernels.device_index()));
  for (const std::int64_t cluster : {16, 8, 4, 3, 2}) {
    const tvm::ffi::Any rows = tvm::ffi::Function::InvokeExternC(nullptr, probe, cluster, std::int64_t{1});
    const auto max_rows = rows.cast<std::int64_t>();
    if (max_rows <= 0) continue;
    if (cluster_tiers_.empty() || max_rows > cluster_tiers_.back().first)
      cluster_tiers_.emplace_back(max_rows, cluster);
  }
}

// ---- package kernels ----

void DeepseekV41DeepGemmIndexer::deep_select(
    const at::Tensor& logits, std::int64_t k, const at::Tensor& end, const at::Tensor& offsets,
    const at::Tensor& page_table, std::int64_t page_size, at::Tensor out) const {
  // Select unsorted indices from BF16 scores, optionally mapping them to pages.
  if (logits.scalar_type() != at::kBFloat16 || logits.dim() != 2 || logits.stride(1) != 1 ||
      (logits.stride(0) * 2) % 128 || out.scalar_type() != at::kInt || out.dim() != 2 ||
      out.size(0) != logits.size(0) || out.size(1) != k || out.stride(1) != 1 || (out.stride(0) * 4) % 32 ||
      k <= 0 || k > kClusterMaxTopk)
    throw std::invalid_argument("invalid DeepSelect top-k input");
  const auto rows = logits.size(0), vocab = logits.size(1);
  auto shape = [](const at::Tensor& t) {
    if (!t.defined()) return std::string("none");
    std::string s = "[";
    for (auto d : t.sizes()) s += std::to_string(d) + ",";
    return s + "] " + std::string(c10::toString(t.scalar_type()));
  };
  for (const auto* t : {&end, &offsets})
    if (t->defined() && (t->dim() != 1 || t->size(0) != rows || t->scalar_type() != at::kInt))
      throw std::invalid_argument("DeepSelect lengths/offsets must be int32 [rows]: logits " + shape(logits) +
                                  ", out " + shape(out) + ", end " + shape(end) + ", offsets " +
                                  shape(offsets) + ", page_table " + shape(page_table));
  if (!rows) return;
  const bool page = page_table.defined();
  std::int64_t bucket = k <= 512 ? 512 : 1024, cluster = 1;
  if (vocab > kClusterMinVocab)
    for (const auto& [max_rows, size] : cluster_tiers_)
      if (rows <= max_rows) {
        bucket = kClusterMaxTopk;
        cluster = size;
        break;
      }
  const auto name = "deep_select_topk_bf16_t_int32_t_false_false_false_" + std::to_string(bucket) + "_" +
                    std::to_string(cluster) + (page ? "_true" : "_false");
  const auto fn = kernels_->tvm_function(module_name(*kernels_, name), "topk");
  const std::int64_t storage_bytes =
      static_cast<std::int64_t>(logits.storage().nbytes()) - logits.storage_offset() * 2;
  std::optional<tvm_bridge::DlView> end_view, offset_view, table_view;
  std::optional<tvm::ffi::TensorView> end_tv, offset_tv, table_tv;
  tvm_bridge::DlView in(logits), idx(out);
  const auto end_arg = optional_view(end_view, end_tv, end);
  const auto offset_arg = optional_view(offset_view, offset_tv, offsets);
  const auto table_arg = optional_view(table_view, table_tv, page_table);
  tvm_bridge::StreamScope stream(logits.device());
  tvm::ffi::Function::InvokeExternC(nullptr, fn, in.view(), tvm::ffi::AnyView(), idx.view(),
      tvm::ffi::AnyView(), end_arg, offset_arg, table_arg,
      static_cast<std::uint32_t>(page ? page_size : 0), static_cast<std::uint32_t>(k), storage_bytes,
      std::int32_t{-1}, page ? 0.0f : -std::numeric_limits<float>::infinity(), false);
}

void DeepseekV41DeepGemmIndexer::amax8(const at::Tensor& logits, const at::Tensor& lens,
                                       at::Tensor keys) const {
  // A zero top-k bound scores every candidate block.
  const auto fn = kernels_->tvm_function(module_name(*kernels_, "dpsk_v4_block_amax_true_bf16_t_fp32_t"),
                                         "amax8_varlen");
  tvm_bridge::DlView sv(logits), lv(lens), kv(keys);
  tvm_bridge::StreamScope stream(logits.device());
  tvm::ffi::Function::InvokeExternC(nullptr, fn, sv.view(), lv.view(), kv.view(), std::uint32_t{0});
}

at::Tensor DeepseekV41DeepGemmIndexer::sort_candidate_blocks(
    at::Tensor blocks, const at::Tensor& lens, const at::Tensor& page_table,
    std::int64_t page_size) const {
  auto pages = at::empty_like(blocks);
  const auto fn = kernels_->tvm_function(module_name(*kernels_, "dpsk_v4_candidate_block_table_true"),
                                         "transform");
  tvm_bridge::DlView bv(blocks), lv(lens), tv(page_table), pv(pages);
  tvm_bridge::StreamScope stream(blocks.device());
  tvm::ffi::Function::InvokeExternC(nullptr, fn, bv.view(), lv.view(), tv.view(), pv.view(),
                                    static_cast<std::uint32_t>(page_size));
  return pages;
}

void DeepseekV41DeepGemmIndexer::topk_bf16_small(const at::Tensor& logits, const at::Tensor& lens,
                                                 const at::Tensor& page_table, at::Tensor out,
                                                 std::int64_t page_size) const {
  const auto fn = kernels_->tvm_function(module_name(*kernels_, "dpsk_v4_topk_bf16_small_true"),
                                         "topk_transform");
  tvm_bridge::DlView sv(logits), lv(lens), tv(page_table), ov(out);
  tvm_bridge::StreamScope stream(logits.device());
  tvm::ffi::Function::InvokeExternC(nullptr, fn, sv.view(), lv.view(), tv.view(), ov.view(),
                                    static_cast<std::uint32_t>(page_size));
}

std::pair<at::Tensor, at::Tensor> DeepseekV41DeepGemmIndexer::candidate_row_lens(
    const at::Tensor& lens) const {
  auto l = lens.to(at::kInt);
  auto nblocks = at::floor_divide(l + (kCandidateBlock - 1), kCandidateBlock).to(at::kInt).contiguous();
  auto kept = nblocks.clamp_max(topk_blocks_);
  auto valid = (kept - 1) * kCandidateBlock + at::remainder(l - 1, kCandidateBlock) + 1;
  valid = at::where(l > 0, valid, at::zeros_like(valid)).to(at::kInt).contiguous();
  return {nblocks, valid};
}

DeepseekV41DeepGemmIndexer::PackedQuery DeepseekV41DeepGemmIndexer::pack_query(
    const DeepseekV41Indexer& indexer, const at::Tensor& x, const at::Tensor& q_lora,
    const at::Tensor& freqs_real, const at::Tensor& positions) const {
  // Index query and head weights, then RoPE + FP4 pack of the query.
  auto raw = indexer.query_projection(q_lora).contiguous();
  auto head_weights = indexer.head_weights_raw(x).contiguous();
  const auto rows = raw.size(0), heads = raw.size(1), dim = raw.size(2);
  if (raw.scalar_type() != at::kBFloat16 || head_weights.scalar_type() != at::kBFloat16 ||
      head_weights.sizes() != at::IntArrayRef({rows, heads}) || freqs_real.scalar_type() != at::kFloat ||
      freqs_real.dim() != 2 || freqs_real.size(1) != indexer.rope_dim())
    throw std::invalid_argument("invalid V4.1 index query projection");
  auto payload = at::empty({rows * heads, dim / 2}, raw.options().dtype(at::kChar));
  auto scale = at::empty({rows * heads}, raw.options().dtype(at::kInt));
  auto weights = at::empty({rows, heads}, raw.options().dtype(at::kFloat));
  if (rows) {
    const auto name = "dpsk_v4_index_q_rope_pack_" + std::to_string(dim) + "_" +
                      std::to_string(indexer.rope_dim()) + "_true";
    const auto fn = kernels_->tvm_function(module_name(*kernels_, name), "index_q_weights");
    auto freqs = freqs_real.contiguous();
    tvm_bridge::DlView iv(raw), fv(freqs), pv(positions), yv(payload), sv(scale), hv(head_weights), wv(weights);
    tvm_bridge::StreamScope stream(raw.device());
    tvm::ffi::Function::InvokeExternC(nullptr, fn, iv.view(), fv.view(), pv.view(), yv.view(), sv.view(),
                                      hv.view(), wv.view(), indexer.head_weight_scale());
  }
  // The FP4 scorer takes BF16 head weights.
  return {payload.view({rows, heads, dim / 2}), scale.view({rows, heads}), weights.to(at::kBFloat16)};
}

// ---- plans ----

DeepseekV41DeepGemmIndexPlan DeepseekV41DeepGemmIndexer::decode_plan(
    std::int64_t ratio, const DSV4LowRatioMetadata& m, std::int64_t index_page) const {
  DeepseekV41DeepGemmIndexPlan plan;
  const auto rows = m.positions.numel();
  plan.rows_per_request = 1;
  if (m.speculative && !m.decode) {
    plan.rows_per_request = m.extend_lengths.empty() ? 1 : m.extend_lengths.front();
    if (std::any_of(m.extend_lengths.begin(), m.extend_lengths.end(),
                    [&](auto n) { return n != plan.rows_per_request; }) ||
        rows % plan.rows_per_request)
      throw std::invalid_argument("V4.1 SM100 verify indexer needs the same draft rows per request");
  }
  // Rebuild each query row's KV page table from live requests during graph
  // capture as well as eager decode.
  auto full = at::floor_divide(
      m.request_table.slice(1, 0, m.max_sequence_length, page_size_).index_select(0, m.requests),
      page_size_);
  plan.index_page_table = expand_index_page_table(full, page_size_, ratio, index_page);
  plan.max_len = plan.index_page_table.size(1) * index_page;
  plan.seq_lens = m.lengths[ratio].clamp_min(1).to(at::kInt).contiguous();
  if (plan.rows_per_request == 1) {
    // SGLANG_OPT_USE_JIT_INDEXER_METADATA uses the sgl-kernel schedule,
    // bit-identical to DeepGEMM's.
    plan.schedule = ops_->paged_mqa_metadata(plan.seq_lens.view({-1, 1}));
    plan.request_ids = at::arange(rows, plan.seq_lens.options());
  } else {
    plan.schedule = kernels_->deep_gemm().get_paged_mqa_logits_metadata(
        plan.seq_lens.view({-1, plan.rows_per_request}));
    plan.request_ids = m.requests.to(at::kInt).contiguous();
  }
  return plan;
}

DeepseekV41DeepGemmIndexPlan DeepseekV41DeepGemmIndexer::prefill_plan(
    std::int64_t ratio, const DSV4LowRatioMetadata& m, std::int64_t index_page) const {
  DeepseekV41DeepGemmIndexPlan plan;
  if (!m.sparse_prefill) throw std::logic_error("V4.1 SM100 prefill indexer needs the sparse-prefill gather");
  const auto device = m.positions.device();
  std::vector<std::int64_t> starts;
  std::int64_t column = 0;
  for (const auto length : m.sequence_lengths) {
    plan.lens_per_request.push_back(length / ratio);
    starts.push_back(column);
    column += length / ratio;
  }
  // Include compressed positions visible to each request's
  // newest token.
  plan.k_slots = m.sparse_prefill->compressed(ratio, m.page_table).slots.to(at::kLong).contiguous();
  if (plan.k_slots.numel() != column) throw std::logic_error("V4.1 index-K slot count mismatch");
  auto extend = host_ints(m.extend_lengths, device);
  const auto rows = m.positions.numel();
  plan.request_starts = at::repeat_interleave(host_ints(starts, device), extend, 0, rows).to(at::kInt).contiguous();
  plan.compress_lens = m.lengths[ratio].to(at::kInt).contiguous();
  plan.zero_offsets = at::zeros({rows}, plan.compress_lens.options());
  // Each consecutive pair within a request shares the first row's ID.
  auto row = at::arange(rows, extend.options());
  auto request = at::repeat_interleave(at::arange(extend.numel(), extend.options()), extend, 0, rows);
  auto first = (at::cumsum(extend, 0) - extend).index_select(0, request);
  plan.row_pair_ids = (row - at::bitwise_and(row - first, 1)).to(at::kInt).contiguous();
  plan.index_page_table = expand_index_page_table(m.page_table, page_size_, ratio, index_page);
  plan.max_len = plan.index_page_table.size(1) * index_page;
  return plan;
}

// ---- decode / verify ----

void DeepseekV41DeepGemmIndexer::decode(
    const PackedQuery& q, const DeepseekV41DeepGemmIndexPlan& plan, const at::Tensor& cache,
    std::int64_t index_page, bool publish, bool consume, DeepseekV41DeepGemmIndexState& state,
    at::Tensor out) const {
  auto& dg = kernels_->deep_gemm();
  const auto rows = q.q.size(0), heads = q.q.size(1);
  if (!rows) return;
  if (consume) {
    // Decode rows score only their candidate table's blocks.
    if (!state.candidates) throw std::logic_error("V4.1 candidate source did not execute");
    const auto& table = *state.candidates;
    if (table.alt_stream) candidates_ready_.block(c10::cuda::getCurrentCUDAStream(q.q.get_device()));
    auto logits = dg.fp8_fp4_paged_sparse_mqa_logits(q.q.view({rows, 1, heads, q.q.size(2)}),
        q.q_sf.view({rows, 1, heads}), cache, index_page, q.weights, table.schedule, topk_blocks_,
        kCandidateBlock);
    topk_bf16_small(logits, table.valid_lens, table.phys_blocks, out, kCandidateBlock);
    return;
  }
  // Consecutive rows of one request are scored together; publishing the
  // candidate table uses the same grouping.
  const auto n = plan.rows_per_request;
  auto logits = dg.fp8_fp4_paged_mqa_logits(q.q.view({rows / n, n, heads, q.q.size(2)}),
      q.q_sf.view({rows / n, n, heads}), cache, index_page, q.weights,
      plan.seq_lens.view({rows / n, n}), plan.index_page_table.slice(0, 0, rows, n), plan.schedule,
      plan.max_len);
  // During capture the candidate table is built on a side stream while this
  // stream goes on; the table keeps the logits alive.
  const bool alt = publish && get_is_capture_mode();
  const auto stream = c10::cuda::getCurrentCUDAStream(logits.get_device());
  const auto chain = alt ? deepseek_v4_alt_stream(logits.get_device(), 3) : stream;
  if (alt) {
    logits_ready_.record(stream);
    logits_ready_.block(chain);
  }
  // topk_transform_paged_bf16 (DeepSelect with the page transform).
  deep_select(logits, out.size(1), plan.seq_lens, {}, plan.index_page_table, index_page, out);
  if (!publish) return;
  c10::cuda::CUDAStreamGuard guard(chain);
  auto [nblocks, valid] = candidate_row_lens(plan.seq_lens);
  auto keys = at::empty({rows, (plan.max_len + 4 * kCandidateBlock - 1) / (4 * kCandidateBlock) * 4},
                        logits.options().dtype(at::kFloat));
  amax8(logits, plan.seq_lens, keys);
  auto topk_plan = at::empty({rows + 1, 2}, nblocks.options());
  ops_->plan_topk_v2(nblocks, topk_plan);
  auto blocks = ops_->topk_raw_v2(keys, nblocks, topk_plan, topk_blocks_);
  auto phys = sort_candidate_blocks(blocks, plan.seq_lens, plan.index_page_table, index_page);
  auto schedule = dg.get_paged_sparse_mqa_logits_metadata(plan.seq_lens, plan.index_page_table,
      plan.request_ids, index_page, blocks, kCandidateBlock);
  if (alt) candidates_ready_.record(chain);
  state.candidates = DeepseekV41CandidateTable{blocks, schedule, phys, valid, logits, alt};
}

// ---- extend ----

void DeepseekV41DeepGemmIndexer::prefill(
    const PackedQuery& q, const DeepseekV41DeepGemmIndexPlan& plan, const at::Tensor& cache,
    std::int64_t index_page, bool publish, bool consume, DeepseekV41DeepGemmIndexState& state,
    at::Tensor out_pages, at::Tensor out_raw) const {
  auto& dg = kernels_->deep_gemm();
  const auto rows = q.q.size(0), heads = q.q.size(1);
  const auto widest = plan.lens_per_request.empty() ? 0 :
      *std::max_element(plan.lens_per_request.begin(), plan.lens_per_request.end());
  if (!rows || !plan.k_slots.numel() || !widest) return;
  if (consume) {
    // Prefill rows score only their candidate table's blocks.
    if (!state.candidates) throw std::logic_error("V4.1 candidate source did not execute");
    const auto& table = *state.candidates;
    auto logits = dg.fp8_fp4_paged_sparse_mqa_logits(q.q.view({rows, 1, heads, q.q.size(2)}),
        q.q_sf.view({rows, 1, heads}), cache, index_page, q.weights, table.schedule, topk_blocks_,
        kCandidateBlock);
    topk_bf16_small(logits, table.valid_lens, table.blocks, out_raw, kCandidateBlock);
  } else {
    // Gather the visible keys once and score the query rows in tiles.
    auto [payload, scales] = cache_->gather_index(cache, plan.k_slots, index_page);
    const auto width = align_up(widest, kFlatLogitsWidthAlign);
    const auto row_alignment = 128 / heads;
    const auto row_bytes = align_up(width, 256) * 4;
    std::int64_t tile_rows = rows;
    if (align_up(rows, row_alignment) * row_bytes > kScoreBudgetBytes) {
      const auto fit = std::max<std::int64_t>(kScoreBudgetBytes / row_bytes, 1);
      if (fit < align_up(rows, row_alignment))
        tile_rows = std::max(row_alignment, fit / row_alignment * row_alignment);
    }
    at::Tensor nblocks, valid, blocks;
    if (publish) {
      std::tie(nblocks, valid) = candidate_row_lens(plan.compress_lens);
      blocks = at::empty({rows, topk_blocks_}, plan.compress_lens.options());
    }
    for (std::int64_t begin = 0; begin < rows; begin += tile_rows) {
      const auto n = std::min(tile_rows, rows - begin);
      auto starts = plan.request_starts.narrow(0, begin, n);
      auto lens = plan.compress_lens.narrow(0, begin, n);
      auto offsets = plan.zero_offsets.narrow(0, begin, n);
      auto logits = dg.fp8_fp4_mqa_logits(q.q.narrow(0, begin, n), q.q_sf.narrow(0, begin, n), payload,
          scales, q.weights.narrow(0, begin, n), starts, (starts + lens).contiguous(), width);
      deep_select(logits, out_raw.size(1), lens, offsets, {}, 0, out_raw.narrow(0, begin, n));
      if (publish) {
        const auto width_blocks = (logits.size(1) + kCandidateBlock - 1) / kCandidateBlock;
        auto keys = at::empty({n, (width_blocks + 3) / 4 * 4}, logits.options().dtype(at::kFloat));
        amax8(logits, lens, keys);
        ops_->topk_ragged_v2(keys, nblocks.narrow(0, begin, n), offsets, blocks.narrow(0, begin, n));
      }
    }
    if (publish) {
      auto phys = sort_candidate_blocks(blocks, plan.compress_lens, plan.index_page_table, index_page);
      auto schedule = dg.get_paged_sparse_mqa_logits_metadata(plan.compress_lens, plan.index_page_table,
          plan.row_pair_ids, index_page, blocks, kCandidateBlock);
      state.candidates = DeepseekV41CandidateTable{blocks, schedule, phys, valid};
    }
  }
  // Map request-local selections back to KV pool slots, preserving padding.
  auto chosen = out_raw >= 0;
  auto columns = (plan.request_starts.to(at::kLong).unsqueeze(1) + out_raw.to(at::kLong).clamp_min(0))
                     .clamp_max(plan.k_slots.numel() - 1);
  auto slots = plan.k_slots.index_select(0, columns.flatten()).view(columns.sizes());
  out_pages.narrow(1, 0, out_raw.size(1)).copy_(at::where(chosen, slots, at::full_like(slots, -1)));
}

void DeepseekV41DeepGemmIndexer::index(
    const DeepseekV41Indexer& indexer, std::int64_t ratio, bool first_of_ratio, bool publish,
    bool consume, const at::Tensor& x, const at::Tensor& q_lora, const at::Tensor& freqs_real,
    const at::Tensor& index_cache, DSV4LowRatioMetadata& m) const {
  if (ratio != 1 && ratio != 2) throw std::invalid_argument("V4.1 SM100 indexer serves ratios 1 and 2");
  if ((publish || consume) && topk_blocks_ <= 0)
    throw std::invalid_argument("V4.1 candidate layers need candidate_topk_blocks > 0");
  if (index_cache.dim() != 2 || index_cache.scalar_type() != at::kByte || index_cache.size(1) % 68)
    throw std::invalid_argument("invalid V4.1 index-K pool");
  const auto index_page = index_cache.size(1) / 68;
  c10::cuda::CUDAGuard guard(x.device());
  if (!m.deep_gemm_index) m.deep_gemm_index = std::make_shared<DeepseekV41DeepGemmIndexState>();
  auto& state = *m.deep_gemm_index;
  const bool paged = m.decode || m.speculative;
  auto& plan = state.plans[ratio];
  if (first_of_ratio || !plan)
    plan = paged ? decode_plan(ratio, m, index_page) : prefill_plan(ratio, m, index_page);
  if (publish) state.candidates.reset();
  const auto rows = x.size(0);
  m.selected[ratio] = at::full({rows, (topk_ + 63) / 64 * 64}, -1, x.options().dtype(at::kInt));
  m.raw_selected[ratio] = at::full({rows, topk_}, -1, x.options().dtype(at::kInt));
  auto q = pack_query(indexer, x, q_lora, freqs_real, m.positions);
  if (paged) {
    if (!plan->max_len) return;
    decode(q, *plan, index_cache, index_page, publish, consume, state,
           m.selected[ratio].narrow(1, 0, topk_));
    return;
  }
  prefill(q, *plan, index_cache, index_page, publish, consume, state, m.selected[ratio],
          m.raw_selected[ratio]);
}

}  // namespace qvac_grid
