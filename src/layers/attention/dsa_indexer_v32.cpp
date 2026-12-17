// The DSA indexer for unpooled per-token index keys.
#include "qvac_grid/layers/attention/dsa_indexer.h"
#include "qvac_grid/layers/attention/dsa_attention_backend.h"
#include "qvac_grid/kernels/deep_gemm_aot.h"
#include "qvac_grid/layers/attention/mqa_logits_utils.h"
#include "qvac_grid/kernels/topk_ops.h"
#include "qvac_grid/model_executor/breakable_cuda_graph.h"
#include <ATen/cuda/CUDAGraphsUtils.cuh>
#include <c10/cuda/CUDAGuard.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace qvac_grid {
namespace {
DsaIndexerConfig validate(DsaIndexerConfig c) {
  // The fused writers fix head_dim 128, rope_head_dim 64 and interleaved
  // indexer RoPE. top-k v2 and fast_topk_transform_fused cap index_topk at 2048.
  if (c.n_heads <= 0 || c.head_dim != 128 || c.rope_head_dim != 64 ||
      c.index_topk <= 0 || c.index_topk > 2048 || !(c.k_norm_eps > 0))
    throw std::invalid_argument("DSA V3.2 indexer requires positive heads, index_head_dim 128, "
        "rope_head_dim 64 and 0 < index_topk <= 2048");
  if (!c.rope_interleave)
    throw std::invalid_argument("DSA indexer over unpooled index keys supports "
        "indexer_rope_interleave=true only");
  return c;
}
}  // namespace

DsaIndexer::DsaIndexer(DsaIndexerConfig config, at::Tensor weight, at::Tensor bias,
    at::Tensor cos_sin, const PackageKernels& kernels)
    : config_(validate(config)), norm_weight_(std::move(weight)), norm_bias_(std::move(bias)),
      cos_sin_(std::move(cos_sin)), kernels_(kernels) {
  const at::Device device(at::kCUDA, kernels.device_index());
  if (!norm_weight_.defined() || !norm_bias_.defined() || !cos_sin_.defined() ||
      norm_weight_.device() != device || norm_bias_.device() != device || cos_sin_.device() != device ||
      norm_weight_.scalar_type() != at::kFloat || norm_bias_.scalar_type() != at::kFloat ||
      norm_weight_.numel() != config_.head_dim || norm_bias_.numel() != config_.head_dim ||
      cos_sin_.scalar_type() != at::kFloat || cos_sin_.dim() != 2 ||
      cos_sin_.size(1) != config_.rope_head_dim || !cos_sin_.is_contiguous())
    throw std::invalid_argument("DSA V3.2 indexer requires FP32 [head_dim] LayerNorm weight/bias and an "
        "FP32 [max_position, rope_head_dim] cos/sin cache on the package device");
}

double DsaIndexer::head_gate_scale() const {
  // Indexer.softmax_scale * n_heads**-0.5 (q_scale_gate).
  return std::pow(static_cast<double>(config_.head_dim), -0.5) *
      std::pow(static_cast<double>(config_.n_heads), -0.5);
}

void DsaIndexer::store_keys(const at::Tensor& key, const at::Tensor& positions,
    const at::Tensor& loc, std::int64_t layer_id, DSATokenToKVPool& pool) const {
  // _fused_k_prepare_and_store. Shared (skip-topk) layers own no index cache.
  const auto& buffer = pool.get_index_k_with_scale_buffer(layer_id);
  if (!buffer.size(0))
    throw std::invalid_argument("DSA V3.2 indexer layer " + std::to_string(layer_id) +
        " has no index cache; shared (skip-topk) layers reuse the previous layer's indices");
  dsa_indexer_fused_k_store(kernels_, key, buffer, loc, norm_weight_, norm_bias_,
      config_.k_norm_eps, cos_sin_, positions, pool.descriptor().index_page_size(), config_.use_pdl);
}

at::Tensor DsaIndexer::forward(const DsaIndexerInputs& in, const at::Tensor& positions,
    std::int64_t layer_id, ForwardBatch& batch, AttentionBackend& backend,
    DSATokenToKVPool& pool, TopkV2Ops& topk, bool return_indices) const {
  const auto& d = pool.descriptor();
  const auto tokens = in.key.defined() ? in.key.size(0) : -1;
  if (d.index_kpool != 1 || d.index_kpool_compress || d.index_head_dim != config_.head_dim ||
      d.index_page_size() != 64 || !in.query.defined() || !in.key.defined() || !in.weights.defined() ||
      in.query.dim() != 3 || in.query.size(0) != tokens || in.query.size(1) != config_.n_heads ||
      in.query.size(2) != config_.head_dim || in.key.dim() != 2 || in.key.size(1) != config_.head_dim ||
      in.weights.dim() != 2 || in.weights.size(0) != tokens || in.weights.size(1) != config_.n_heads ||
      !positions.defined() || positions.dim() != 1 || positions.numel() < tokens)
    throw std::invalid_argument("DSA V3.2 indexer requires an unpooled 64-token-page index pool and "
        "query [tokens, n_heads, head_dim], key [tokens, head_dim], weights [tokens, n_heads] and positions");
  if (BreakableCudaGraph::active() && batch.forward_mode == ForwardMode::EXTEND) {
    // As the pooled indexer: capture only a padded output and resolve the
    // live request metadata at each break.
    auto output = at::empty({return_indices ? tokens : 0, config_.index_topk},
        in.key.options().dtype(at::kInt));
    (void)BreakableCudaGraph::eager({in.query, in.key, in.weights, positions, output},
        [this, layer_id, &batch, &backend, &pool, &topk, return_indices](const auto& inputs) {
          const auto n = batch.extend_num_tokens.value_or(-1);
          if (batch.forward_mode != ForwardMode::EXTEND || n < 0 || n > inputs[1].size(0) ||
              n > inputs[3].size(0))
            throw std::invalid_argument("invalid DSA V3.2 indexer breakable prefill token count or input rows");
          DsaIndexerInputs live{inputs[0].narrow(0, 0, n), inputs[1].narrow(0, 0, n),
                                inputs[2].narrow(0, 0, n)};
          auto result = forward_impl(live, inputs[3].narrow(0, 0, n), layer_id, batch,
              backend, pool, topk, return_indices);
          if (return_indices) {
            inputs[4].narrow(0, 0, n).copy_(result);
            inputs[4].slice(0, n).fill_(-1);
          }
          return BreakableCudaGraph::Tensors{};
        }, /*defer_to_replay=*/true);
    return return_indices ? output : at::Tensor();
  }
  return forward_impl(in, positions, layer_id, batch, backend, pool, topk, return_indices);
}

at::Tensor DsaIndexer::forward_impl(const DsaIndexerInputs& in, const at::Tensor& positions,
    std::int64_t layer_id, ForwardBatch& batch, AttentionBackend& backend,
    DSATokenToKVPool& pool, TopkV2Ops& topk, bool return_indices) const {
  const auto& d = pool.descriptor();
  const auto tokens = in.key.size(0);
  auto* metadata = backend.get_indexer_metadata(layer_id, batch);
  if (!metadata) return {};
  auto* m = dynamic_cast<DsaIndexerMetadata*>(metadata);
  if (!m) throw std::invalid_argument("DSA V3.2 indexer received a different backend's metadata");
  const auto rows = m->expanded_seq_lens.numel();
  const bool paged = is_decode(batch.forward_mode) || is_target_verify(batch.forward_mode) ||
      is_draft_extend_v2(batch.forward_mode);
  const auto& loc = batch.out_cache_loc;
  if ((!paged && batch.forward_mode != ForwardMode::EXTEND) || rows <= 0 || rows > tokens ||
      loc.numel() < rows || loc.numel() > tokens ||
      (paged && (!m->pooled_schedule.defined() || !m->pooled_topk_plan.defined())) ||
      (!paged && (!m->k_start.defined() || batch.seq_lens_cpu.size() != batch.batch_size)))
    throw std::invalid_argument("DSA V3.2 indexer requires prepared unpooled decode/verify/extend metadata");
  const c10::cuda::CUDAGuard guard(in.key.device());
  // Keys for every written slot (padded graph rows write the reserved slot).
  store_keys(in.key.narrow(0, 0, loc.numel()), positions.narrow(0, 0, loc.numel()), loc, layer_id, pool);
  if (!return_indices) return {};
  const auto pad = [&](const at::Tensor& selected) {
    if (selected.size(0) == tokens) return selected;
    auto out = at::full({tokens, selected.size(1)}, -1, selected.options());
    out.narrow(0, 0, selected.size(0)).copy_(selected);
    return out;
  };
  const auto& page_table = m->pooled_real_page_table;  // 64-token physical pages
  // _should_skip_logits_computation / _forward_cuda_k_only: when every
  // sequence fits in index_topk, all valid positions are selected.
  if (!paged && *std::max_element(batch.seq_lens_cpu.begin(), batch.seq_lens_cpu.end()) <= config_.index_topk) {
    auto dummy = at::zeros({rows, config_.index_topk}, in.key.options().dtype(at::kFloat));
    if (rows == page_table.size(0) && m->pooled_topk_plan.defined())
      return pad(topk.transform_paged_v2(dummy, m->expanded_seq_lens, page_table, 64,
          m->pooled_topk_plan, config_.index_topk));
    return pad(topk.transform_paged(dummy, m->expanded_seq_lens, m->page_table_1,
        m->extend_cu_seqlens_q, config_.index_topk));
  }
  auto [q_fp8, gate] = dsa_indexer_fused_q(kernels_, in.query.narrow(0, 0, rows).contiguous(),
      in.weights.narrow(0, 0, rows), head_gate_scale(), cos_sin_, positions.narrow(0, 0, rows),
      config_.use_pdl);
  auto& gemm = kernels_.deep_gemm();
  if (paged) {
    // _get_topk_paged (DeepGEMM split path): rows beyond the SM count run in
    // SM-count chunks with their own schedule, as _chunked_fp8_paged_mqa_logits.
    const auto& cache = pool.get_index_k_with_scale_buffer(layer_id);
    const auto max_len = page_table.size(1) * d.index_page_size();
    const auto weights = gate.squeeze(-1);
    const auto sms = gemm.num_sms();
    at::Tensor logits;
    if (rows <= sms) {
      logits = gemm.fp8_paged_mqa_logits(q_fp8.unsqueeze(1), cache, weights,
          m->pooled_context_lens, page_table, m->pooled_schedule, max_len);
    } else {
      std::vector<at::Tensor> chunks;
      for (std::int64_t start = 0; start < rows; start += sms) {
        const auto count = std::min(sms, rows - start);
        const auto lens = m->pooled_context_lens.narrow(0, start, count).contiguous();
        chunks.push_back(gemm.fp8_paged_mqa_logits(q_fp8.narrow(0, start, count).unsqueeze(1),
            cache, weights.narrow(0, start, count).contiguous(), lens,
            page_table.narrow(0, start, count).contiguous(),
            gemm.get_paged_mqa_logits_metadata(lens), max_len));
      }
      logits = at::cat(chunks);
    }
    return pad(topk.transform_paged_v2(logits, m->expanded_seq_lens, page_table, 64,
        m->pooled_topk_plan, config_.index_topk));
  }
  // _get_topk_ragged: gather every request's keys, then score the packed rows.
  auto [key_fp8, key_scale] = dsa_indexer_gather_keys(kernels_,
      pool.get_index_k_with_scale_buffer(layer_id), page_table, m->seq_lens_int32,
      m->ragged_k_rows, m->max_seq_len, d.index_page_size(), d.index_head_dim);
  // _pad_heads_for_deep_gemm: fewer than 32 heads are zero-padded to 32.
  auto q = q_fp8;
  auto w = gate.squeeze(-1);
  if (config_.n_heads < 32) {
    q = at::constant_pad_nd(q.view(at::kByte), {0, 0, 0, 32 - config_.n_heads}).view(at::kFloat8_e4m3fn);
    w = at::constant_pad_nd(w, {0, 32 - config_.n_heads});
  }
  auto chunk_rows = rows;
  if (at::cuda::currentStreamCaptureStatus() == at::cuda::CaptureStatus::None) {
    const auto [chunk, budget] = mqa_logits::should_chunk(rows, m->ragged_k_rows,
        // Static budget only: cudaMemGetInfo per indexer layer stalls prefill.
        [&] { return mqa_logits::budget_bytes(in.key.get_device(), config_.mem_fraction_static, false); });
    if (chunk) chunk_rows = mqa_logits::rows_per_chunk(rows,
        mqa_logits::row_bytes(m->ragged_k_rows), budget).value_or(rows);
  }
  at::Tensor result;
  for (std::int64_t start = 0; start < rows; start += chunk_rows) {
    const auto count = std::min(chunk_rows, rows - start);
    const auto ks = m->k_start.narrow(0, start, count);
    auto logits = gemm.fp8_mqa_logits(q.narrow(0, start, count).contiguous(), key_fp8, key_scale,
        w.narrow(0, start, count).contiguous(), ks.contiguous(),
        m->k_end.narrow(0, start, count).contiguous(), 0, false);
    const auto lengths = m->expanded_seq_lens.narrow(0, start, count).contiguous();
    if (chunk_rows == rows)
      return pad(topk.transform_paged(logits, lengths, m->page_table_1,
          m->extend_cu_seqlens_q, config_.index_topk, ks.contiguous()));
    // Chunked rows map through their own request's page-table row.
    const auto row_table = m->page_table_1.index_select(0,
        m->query_to_batch.narrow(0, start, count).to(at::kLong)).contiguous();
    auto selected = topk.transform_paged(logits, lengths, row_table,
        at::arange(count + 1, lengths.options()), config_.index_topk, ks.contiguous());
    if (!result.defined()) result = at::full({tokens, selected.size(1)}, -1, selected.options());
    result.narrow(0, start, count).copy_(selected);
  }
  return result;
}
}  // namespace qvac_grid
