#include "qvac_grid/layers/attention/dsa_indexer.h"
#include "qvac_grid/layers/attention/dsa_attention_backend.h"
#include "qvac_grid/kernels/deep_gemm_aot.h"
#include "qvac_grid/layers/attention/mqa_logits_utils.h"
#include "qvac_grid/kernels/topk_ops.h"
#include "qvac_grid/model_executor/breakable_cuda_graph.h"
#include <ATen/cuda/CUDAGraphsUtils.cuh>
#include <c10/cuda/CUDAGuard.h>
#include <cmath>
#include <algorithm>
#include <limits>
#include <numeric>

namespace qvac_grid {
namespace {
DsaIndexerOptions validate(DsaIndexerOptions o) {
  if (o.hidden_size <= 0 || o.q_lora_rank <= 0 || o.n_heads <= 0 ||
      o.head_dim < 8 || o.head_dim > 32768 || (o.head_dim & (o.head_dim - 1)) ||
      o.n_heads > std::numeric_limits<std::int64_t>::max() / o.head_dim ||
      o.pool_size <= 1 || 64 % o.pool_size || o.block_size <= 0 ||
      (o.block_size & (o.block_size - 1)) || o.head_dim % o.block_size)
    throw std::invalid_argument("DSA pooled NoPE indexer requires positive dimensions, power-of-two head/block widths and a pool dividing 64");
  return o;
}
LinearOptions linear_options(LinearOptions o, const std::string& prefix, bool head_gate = false) {
  o.prefix = prefix;
  o.bias = false;
  if (head_gate) { o.params_dtype = at::kFloat; o.quant_config = nullptr; }
  return o;
}
bool capture_mtp_seed(const ForwardBatch& batch) {
  return batch.spec_info && batch.spec_info->dsa_seed_topk_capture.defined() &&
      (batch.forward_mode == ForwardMode::EXTEND || is_draft_extend_v2(batch.forward_mode));
}
void write_mtp_seed(const ForwardBatch& batch, const at::Tensor& indices) {
  if (!capture_mtp_seed(batch)) return;
  const auto& spec = *batch.spec_info;
  if (!indices.defined()) throw std::logic_error("DSA indexer did not produce the requested MTP seed");
  // Fused top-k already exports physical slots for PAGED and RAGGED. Select
  // last-per-request before copying.
  const auto selected = spec.dsa_seed_topk_select.defined()
      ? indices.index_select(0, spec.dsa_seed_topk_select)
      : indices.narrow(0, 0, spec.dsa_seed_topk_capture.size(0));
  if (selected.sizes() != spec.dsa_seed_topk_capture.sizes() ||
      selected.scalar_type() != spec.dsa_seed_topk_capture.scalar_type() ||
      selected.device() != spec.dsa_seed_topk_capture.device())
    throw std::invalid_argument("DSA MTP seed buffer differs from selected indexer rows");
  spec.dsa_seed_topk_capture.copy_(selected);
}
}
DsaIndexerKPool::DsaIndexerKPool(ModelWeights& weights, const std::string& prefix,
    DsaIndexerOptions options, LinearOptions linear, const PackageKernels& kernels)
    : options_(validate(options)), kernels_(kernels),
      wq_b_(options_.q_lora_rank, options_.n_heads * options_.head_dim,
          linear_options(linear, prefix + ".wq_b")),
      wk_(options_.hidden_size, options_.head_dim, linear_options(linear, prefix + ".wk")),
      weights_proj_(options_.hidden_size, options_.n_heads,
          linear_options(linear, prefix + ".weights_proj", true)),
      k_norm_(weights, prefix + ".k_norm", options_.head_dim, 1e-6, kernels, linear.device) {
  if (linear.params_dtype != at::kBFloat16)
    throw std::invalid_argument("DSA pooled indexer currently requires BF16 activations");
  weights.add(wq_b_, prefix + ".wq_b");
  weights.add(wk_, prefix + ".wk");
  weights.add(weights_proj_, prefix + ".weights_proj");
  auto o = at::TensorOptions().device(linear.device);
  gate_ = at::empty({options_.head_dim, options_.hidden_size}, o.dtype(at::kBFloat16));
  ape_ = at::zeros({options_.pool_size, options_.head_dim}, o.dtype(at::kFloat));
  weights.add(prefix + ".index_kpool_compress_gate", gate_);
  weights.add(prefix + ".index_kpool_compress_ape", ape_);
}
DsaIndexerProjection DsaIndexerKPool::project(const at::Tensor& q_lora, const at::Tensor& hidden) const {
  if (hidden.device() != gate_.device() || q_lora.device() != hidden.device() ||
      hidden.scalar_type() != at::kBFloat16 || q_lora.scalar_type() != at::kBFloat16 ||
      hidden.dim() != 2 || q_lora.dim() != 2 || hidden.size(0) != q_lora.size(0) ||
      hidden.size(1) != options_.hidden_size || q_lora.size(1) != options_.q_lora_rank)
    throw std::invalid_argument("DSA indexer projections require BF16 [tokens,hidden] and [tokens,q_lora_rank] on the package device");
  const c10::cuda::CUDAGuard guard(hidden.device());
  DsaIndexerProjection out;
  auto q = wq_b_.forward(q_lora).reshape({hidden.size(0), options_.n_heads, options_.head_dim});
  out.key = k_norm_.forward(wk_.forward(hidden));
  out.query = dsa_indexer_rotate(kernels_, q);
  out.gate_score = at::linear(hidden, gate_);
  out.head_weights = weights_proj_.forward(hidden.to(at::kFloat)) * std::pow(options_.n_heads, -0.5);
  auto quant = dsa_indexer_act_quant(kernels_, out.query, options_.block_size, options_.round_scale);
  out.q_fp8 = std::move(quant.first); out.q_scale = std::move(quant.second);
  out.logits_weights = out.head_weights.unsqueeze(-1) * out.q_scale * std::pow(options_.head_dim, -0.5);
  return out;
}

at::Tensor DsaIndexerKPool::forward(const at::Tensor& q_lora, const at::Tensor& hidden,
    std::int64_t layer_id, ForwardBatch& batch, AttentionBackend& backend,
    DSATokenToKVPool& pool, TopkV2Ops& topk, bool return_indices) const {
  if (BreakableCudaGraph::active() && batch.forward_mode == ForwardMode::EXTEND) {
    if (!hidden.defined() || !q_lora.defined() || hidden.dim() != 2 || q_lora.dim() != 2 ||
        !hidden.is_cuda() || q_lora.device() != hidden.device())
      throw std::invalid_argument("DSA breakable indexer requires padded CUDA hidden and query tensors");
    // Plans and write counts are request-specific.
    // Capture only a padded output buffer; resolve live metadata at each break.
    // As with all breakable callbacks, the owner keeps batch/backend/pools alive.
    auto output = at::empty({return_indices ? hidden.size(0) : 0,
        options_.index_topk + options_.pool_size - 1}, hidden.options().dtype(at::kInt));
    (void)BreakableCudaGraph::eager({hidden, q_lora, output},
        [this, layer_id, &batch, &backend, &pool, &topk, return_indices](const auto& inputs) {
          const auto n = batch.extend_num_tokens.value_or(-1);
          if (batch.forward_mode != ForwardMode::EXTEND || n < 0 ||
              n > inputs[0].size(0) || n > inputs[1].size(0) || n > batch.positions.numel())
            throw std::invalid_argument("invalid pooled-indexer breakable prefill token count or input rows");
          auto result = forward_impl(inputs[1].narrow(0, 0, n), inputs[0].narrow(0, 0, n),
              layer_id, batch, backend, pool, topk, return_indices || capture_mtp_seed(batch));
          write_mtp_seed(batch, result);
          if (return_indices) {
            if (!batch.extend_seq_lens_cpu)
              throw std::invalid_argument("pooled-indexer prefill requires logical extend lengths");
            const auto logical = std::accumulate(batch.extend_seq_lens_cpu->begin(),
                batch.extend_seq_lens_cpu->end(), std::int64_t{0});
            // The bridge accepts either logical or MLP-padded index rows. Only
            // live queries enter the captured attention segment; padding must
            // stay invalid even when the indexer returns physical rows.
            if (!result.defined() || result.dim() != 2 || result.size(0) < logical ||
                result.size(0) > n ||
                result.size(1) != inputs[2].size(1))
              throw std::logic_error("pooled-indexer prefill returned an unexpected top-k shape");
            inputs[2].narrow(0, 0, logical).copy_(result.narrow(0, 0, logical));
            inputs[2].slice(0, logical).fill_(-1);
          }
          return BreakableCudaGraph::Tensors{};
        }, /*defer_to_replay=*/true);
    return return_indices ? output : at::Tensor();
  }
  auto result = forward_impl(q_lora, hidden, layer_id, batch, backend, pool, topk,
      return_indices || capture_mtp_seed(batch));
  write_mtp_seed(batch, result);
  // An idle or empty batch is answered with -1 rows whatever return_indices
  // asks; every other path returns an undefined tensor.
  if (is_idle(batch.forward_mode) || batch.seq_lens.numel() == 0) return result;
  return return_indices ? result : at::Tensor();
}

at::Tensor DsaIndexerKPool::forward_impl(const at::Tensor& q_lora, const at::Tensor& hidden,
    std::int64_t layer_id, ForwardBatch& batch, AttentionBackend& backend,
    DSATokenToKVPool& pool, TopkV2Ops& topk, bool return_indices) const {
  auto* metadata = backend.get_indexer_metadata(layer_id, batch);
  if (!metadata) return {};
  // An idle shard may retain prior metadata and physical MLP rows, but must not
  // project queries or write its index cache.
  if (is_idle(batch.forward_mode) || batch.seq_lens.numel() == 0)
    return at::full({hidden.size(0), options_.index_topk + options_.pool_size - 1},
        -1, hidden.options().dtype(at::kInt));
  auto* m = dynamic_cast<DsaIndexerMetadata*>(metadata);
  if (!m) throw std::invalid_argument("DSA pooled indexer received a different backend's metadata");
  const auto& d = pool.descriptor();
  const auto rows = m->expanded_seq_lens.numel();
  const bool decode = is_decode(batch.forward_mode);
  const bool speculative = is_target_verify(batch.forward_mode) || is_draft_extend_v2(batch.forward_mode);
  const bool paged = decode || speculative;
  if ((!paged && batch.forward_mode != ForwardMode::EXTEND) || rows <= 0 ||
      options_.index_topk <= 0 || options_.index_topk % options_.pool_size ||
      options_.pool_size != d.index_kpool || options_.head_dim != d.index_head_dim ||
      options_.head_dim != 128 || (options_.n_heads != 32 && options_.n_heads != 64) ||
      hidden.dim() != 2 || hidden.size(0) < rows ||
      batch.positions.numel() < rows || batch.out_cache_loc.numel() < rows ||
      (paged && (!m->pooled_schedule.defined() || !m->pooled_topk_plan.defined())) ||
      (speculative && !m->write_plan) ||
      (!paged && (!m->device_extend_plan || batch.seq_lens_cpu.size() != batch.batch_size)))
    throw std::invalid_argument("DSA indexer requires prepared pooled SM90 metadata, 32/64 heads and width 128");
  const c10::cuda::CUDAGuard guard(hidden.device());
  // The skip-logits path computes only keys and compression gates.
  // It uses token-level (not pooled-group) top-k and appends unused tail
  // columns. It must not run query projection or MQA logits.
  if (!paged && *std::max_element(batch.seq_lens_cpu.begin(), batch.seq_lens_cpu.end()) <= options_.index_topk) {
    if (return_indices && options_.index_topk != 2048)
      throw std::invalid_argument("short PAGED DSA extend requires index_topk=2048");
    auto key = k_norm_.forward(wk_.forward(hidden));
    auto gate = at::linear(hidden, gate_);
    pool.compress_index_extend(kernels_, layer_id, key, gate, ape_,
        *m->device_extend_plan, options_.round_scale);
    if (!return_indices) return {};
    auto dummy = at::zeros({rows, options_.index_topk}, hidden.options().dtype(at::kFloat));
    auto selected = topk.transform_paged(dummy, m->expanded_seq_lens,
        m->page_table_1, m->extend_cu_seqlens_q, options_.index_topk);
    return at::cat({selected, at::full({rows, options_.pool_size - 1}, -1, selected.options())}, 1);
  }
  auto p = project(q_lora, hidden);
  if (speculative) {
    pool.compress_index_speculative(kernels_, layer_id, p.key.narrow(0, 0, rows),
        p.gate_score.narrow(0, 0, rows), ape_, *m->write_plan,
        batch.out_cache_loc.narrow(0, 0, rows), options_.round_scale);
  } else if (decode) {
    pool.compress_index_decode(kernels_, layer_id, p.key.narrow(0, 0, rows),
        p.gate_score.narrow(0, 0, rows), ape_, m->real_page_table,
        batch.req_pool_indices.narrow(0, 0, rows), batch.positions.narrow(0, 0, rows),
        m->seq_lens_int32, batch.out_cache_loc.narrow(0, 0, rows), options_.round_scale);
  } else {
    pool.compress_index_extend(kernels_, layer_id, p.key, p.gate_score, ape_,
        *m->device_extend_plan, options_.round_scale);
  }
  if (!return_indices) return {};
  auto& gemm = kernels_.deep_gemm();
  DsaTopkMapping mapping;
  mapping.seq_lens = m->expanded_seq_lens;
  mapping.page_table = m->page_table_1;
  mapping.out_rows = hidden.size(0);
  if (paged) {
    auto logits = gemm.fp8_paged_mqa_logits(p.q_fp8.narrow(0, 0, rows).unsqueeze(1),
        pool.get_index_k_with_scale_buffer(layer_id), p.logits_weights.narrow(0, 0, rows).squeeze(-1),
        m->pooled_context_lens, m->pooled_real_page_table, m->pooled_schedule,
        m->pooled_real_page_table.size(1) * d.index_page_size());
    mapping.topk_v2_plan = m->pooled_topk_plan;
    return dsa_kpool_topk(kernels_, topk, logits, m->pooled_seq_lens,
        options_.pool_size, options_.index_topk, mapping);
  }
  const auto& plan = *m->device_extend_plan;
  if (plan.ragged_total_k_rows) {
    pool.gather_index_prefix(kernels_, layer_id, plan.ragged_concat_page_table,
        m->ragged_key, m->ragged_scale);
  }
  mapping.page_table_row_index = m->query_to_batch;
  mapping.row_starts = plan.ragged_q_ks;
  // Reuse the shared memory-budget policy. Real captures record a
  // fixed launch count; eager execution slices independent query rows.
  auto chunk_rows = rows;
  if (at::cuda::currentStreamCaptureStatus() == at::cuda::CaptureStatus::None) {
    const auto [chunk, budget] = mqa_logits::should_chunk(rows, plan.ragged_total_k_rows,
        [&] { return mqa_logits::budget_bytes(hidden.get_device(), options_.mem_fraction_static, true); });
    if (chunk) chunk_rows = mqa_logits::rows_per_chunk(rows,
        mqa_logits::row_bytes(plan.ragged_total_k_rows), budget).value_or(rows);
  }
  at::Tensor result;
  for (std::int64_t start = 0; start < rows; start += chunk_rows) {
    const auto count = std::min(chunk_rows, rows - start);
    auto logits = plan.ragged_total_k_rows
        ? gemm.fp8_mqa_logits(p.q_fp8.narrow(0, start, count).contiguous(),
            m->ragged_key.view(at::kFloat8_e4m3fn), m->ragged_scale,
            p.logits_weights.narrow(0, start, count).squeeze(-1).contiguous(),
            plan.ragged_q_ks.narrow(0, start, count), plan.ragged_q_ke.narrow(0, start, count), 0, true)
        : at::empty({count, 0}, hidden.options().dtype(at::kFloat));
    auto slice = mapping;
    slice.row_starts = mapping.row_starts.narrow(0, start, count);
    slice.seq_lens = mapping.seq_lens.narrow(0, start, count);
    slice.page_table_row_index = mapping.page_table_row_index.narrow(0, start, count);
    slice.out_rows = chunk_rows == rows ? hidden.size(0) : -1;
    auto selected = dsa_kpool_topk(kernels_, topk, logits,
        m->pooled_seq_lens.narrow(0, start, count), options_.pool_size, options_.index_topk, slice);
    if (chunk_rows == rows) return selected;
    if (!result.defined()) result = at::full({hidden.size(0), selected.size(1)}, -1, selected.options());
    result.narrow(0, start, count).copy_(selected);
  }
  return result;
}
}  // namespace qvac_grid
