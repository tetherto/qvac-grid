#include "qvac_grid/utils/word_copy.h"
#include "qvac_grid/layers/attention/dsa_attention_backend.h"
#include "qvac_grid/layers/attention/kv_indices.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/layers/radix_attention.h"
#include "qvac_grid/kernels/deep_gemm_aot.h"
#include "qvac_grid/kernels/topk_ops.h"
#include "qvac_grid/model_executor/breakable_cuda_graph.h"
#include "qvac_grid/layers/attention/attention_graph_utils.h"
#include "qvac_grid/kernels/triton_call_abi.h"
#include "qvac_grid/kernels/tvm_ffi_call.h"
#include <c10/cuda/CUDAStream.h>

#include <algorithm>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace qvac_grid {
namespace {
at::Tensor cumulative(const at::Tensor& lengths) {
  return at::cat({at::zeros({1}, lengths.options()), lengths.cumsum(0, at::kInt)});
}
// Pooled index keys are GLM5-Next's IndexerKPool layout; unpooled keys the
// V3.2 Indexer's. The descriptor, not the model, selects the contract.
bool pooled(const DsaKvPoolDescriptor& d) { return d.index_kpool > 1; }
void validate_options(const DsaKvPoolDescriptor& d, const DsaAttentionOptions& o) {
  if (o.index_topk <= 0 || o.local_heads <= 0 ||
      (pooled(d) ? (d.qk_rope_head_dim || !d.index_kpool_compress || o.index_topk % d.index_kpool)
                 : d.index_kpool_compress))
    throw std::invalid_argument("DSA backend requires positive heads/top-k and either pooled NoPE "
        "MLA with compression and top-k divisible by the pooling factor, or unpooled index keys");
}
// FlashInfer rope_quantize with unit scales: MLA RoPE and FP8 quantization.
void rope_quantize(const PackageKernels& kernels, const at::Tensor& q_rope,
    const at::Tensor& k_rope, const at::Tensor& q_nope, const at::Tensor& k_nope,
    at::Tensor q_rope_out, at::Tensor k_rope_out, at::Tensor q_nope_out,
    at::Tensor k_nope_out, const at::Tensor& cos_sin_cache,
    const at::Tensor& positions, bool is_neox, bool pdl) {
  tvm_ffi_call(kernels.tvm_function("rope", "rope_quantize"), q_rope.device(),
      q_rope, k_rope, q_nope, k_nope, q_rope_out, k_rope_out, q_nope_out, k_nope_out,
      cos_sin_cache, positions, 1.0, 1.0, !is_neox, pdl);
}
}
DsaAttentionBackend::DsaAttentionBackend(DSATokenToKVPool& pool,
    RequestToTokenPool& requests, const PackageKernels& kernels,
    std::shared_ptr<FlashAttentionOps> ops, DsaAttentionOptions options,
    std::shared_ptr<TopkV2Ops> indexer_ops)
    : pool_(pool), requests_(requests), kernels_(kernels), ops_(std::move(ops)), options_(options),
      indexer_ops_(std::move(indexer_ops)) {
  validate_options(pool.descriptor(), options);
  verify_accepts_seq_len_bounds = true;
  // The fused kpool metadata covers pooled keys of this geometry only; other
  // geometries, and unpooled (V3.2) index keys, keep the ordinary metadata
  // implementation.
  const auto& d = pool.descriptor();
  fused_kpool_metadata_ = pooled(d) && d.index_page_size() == 64 &&
      d.index_page_size() % d.index_kpool == 0;
  if (fused_kpool_metadata_)
    require_triton_call_abi(kernels, "dsa_kpool_metadata", "bounded_scan_v1");
  if (options.dense_prefill_kv_len_threshold < 0 || options.max_kv_chunk_capacity <= 0)
    throw std::invalid_argument("DSA dense-prefill threshold must be nonnegative and KV chunk capacity positive");
  const bool flashinfer = options.sparse_backend == "flashinfer_mla_sparse";
  if ((!flashinfer && options.sparse_backend != "fa3" && options.sparse_backend != "trtllm") ||
      !kernels.runtime_compile_enabled())
    throw std::invalid_argument("DSA requires an implemented sparse backend (fa3, flashinfer_mla_sparse or trtllm) and a runtime-compile-enabled kernel package");
  if ((options.dense_backend != "fa3" && options.dense_backend != "trtllm") ||
      (options.dense_backend == "trtllm" && options.sparse_backend != "trtllm"))
    throw std::invalid_argument("DSA dense backend requires FA3 or TRT-LLM with a shared TRT-LLM sparse workspace");
  if ((options.sparse_backend == "fa3" ||
       (options.supports_mha_one_shot && options.dense_backend == "fa3")) && !ops_)
    throw std::invalid_argument("DSA FA3 or dense MHA requires attention operations");
  if (!flashinfer && pool.descriptor().dtype != at::kBFloat16 &&
      (options.sparse_backend != "trtllm" ||
       (options.supports_mha_one_shot && options.dense_backend != "trtllm")))
    throw std::invalid_argument("DSA raw FP8 pool requires TRT-LLM sparse/dense dispatch");
  if (pool.descriptor().qk_rope_head_dim && options.sparse_backend != "trtllm")
    throw std::invalid_argument("DSA RoPE MLA requires the TRT-LLM sparse backend; the FA3 sparse path implements NoPE only");
  if (!requests.req_to_token().is_cuda() ||
      requests.req_to_token().device() != pool.get_key_buffer(pool.descriptor().layer_ids.front()).device() ||
      requests.size() > pool.descriptor().max_running_requests ||
      kernels.device_index() != requests.req_to_token().get_device())
    throw std::invalid_argument("DSA request and KV pools must share a CUDA device and request capacity");
  if (flashinfer) {
    const auto& d = pool.descriptor();
    if (d.dtype != at::kFloat8_e4m3fn || d.qk_rope_head_dim != 0)
      throw std::invalid_argument("FlashInfer sparse MLA requires raw E4M3 NoPE KV");
    flashinfer_mla_ = std::make_unique<FlashInferSparseMla>(kernels, options.local_heads,
        d.kv_lora_rank, options.index_topk + d.index_kpool - 1);
    prefill_attention_backend_str = decode_attention_backend_str = options.sparse_backend;
  } else if (options.sparse_backend == "trtllm") {
    trtllm_ = std::make_unique<TrtllmSparseMla>(kernels, options.workspace_bytes,
        options.max_queries, options.local_heads, options.trtllm_workspace,
        pool.descriptor().qk_rope_head_dim);
    if (options.supports_mha_one_shot && options.dense_backend == "trtllm")
      ragged_ = std::make_unique<TrtllmRaggedAttention>(kernels, trtllm_->workspace());
    prefill_attention_backend_str = decode_attention_backend_str = "trtllm";
  } else {
    prefill_attention_backend_str = "flashmla_sparse";
    decode_attention_backend_str = "fa3";
  }
  // Capture warms single-request metadata, whereas served packed batches can
  // have different upload alignment and page-table stride classes. Resolve this
  // finite family before admission, using the packaged kernels unchanged.
  if (pooled(pool_.descriptor())) warmup_kpool_extend_plan(kernels_, requests_.size(), requests_.max_context_length(),
      pool_.descriptor().index_page_size(), pool_.descriptor().index_kpool);
  warmup_kpool_tail_updates(kernels_, pool_, requests_.size());
}

std::int64_t dsa_speculative_width(const ForwardBatch& b) {
  if (is_draft_extend_v2(b.forward_mode)) {
    const auto* spec = dynamic_cast<const DsaSpecInput*>(b.spec_info.get());
    return spec ? spec->draft_token_num : 0;
  }
  return is_target_verify(b.forward_mode) && b.spec_info ? b.spec_info->uniform_verify_tokens() : 0;
}

std::shared_ptr<DsaAttentionMetadata> DsaAttentionBackend::build_metadata(
    const DSATokenToKVPool& pool, const RequestToTokenPool& requests,
    const ForwardBatch& b, std::int64_t topk, bool full_context) {
  return build_metadata_impl(pool, requests, b, topk, full_context, {});
}
std::shared_ptr<DsaAttentionMetadata> DsaAttentionBackend::build_metadata_impl(
    const DSATokenToKVPool& pool, const RequestToTokenPool& requests,
    const ForwardBatch& b, std::int64_t topk, bool full_context,
    std::shared_ptr<DsaAttentionMetadata> replay, const PackageKernels* fused) {
  const auto& d = pool.descriptor();
  validate_options(d, {topk, 1, false});
  const bool verify = is_target_verify(b.forward_mode), draft_extend = is_draft_extend_v2(b.forward_mode);
  const bool speculative = verify || draft_extend;
  const auto width_spec = dsa_speculative_width(b);
  if (speculative && (width_spec <= 0 ||
      b.batch_size <= 0 || width_spec > std::numeric_limits<std::int32_t>::max() / b.batch_size ||
      b.num_tokens() != b.batch_size * width_spec ||
      (pooled(d) && d.tail_extra_slots != width_spec)))
    throw std::invalid_argument("DSA speculation requires typed fixed draft width, matching tail capacity and dense token rows");
  if ((!is_decode(b.forward_mode) && b.forward_mode != ForwardMode::EXTEND && !speculative) ||
      b.batch_size <= 0 || b.seq_lens_cpu.size() != b.batch_size ||
      b.req_pool_indices_cpu.size() != b.batch_size || b.seq_lens.numel() != b.batch_size ||
      b.req_pool_indices.numel() != b.batch_size || b.seq_lens.device() != requests.req_to_token().device() ||
      b.req_pool_indices.device() != b.seq_lens.device())
    throw std::invalid_argument("DSA metadata requires decode/extend/verify and complete CPU/device batch vectors");
  const auto extra = verify ? width_spec : 0;
  const auto max_len = *std::max_element(b.seq_lens_cpu.begin(), b.seq_lens_cpu.end()) + extra;
  if (*std::min_element(b.seq_lens_cpu.begin(), b.seq_lens_cpu.end()) < (speculative ? 0 : 1) ||
      max_len > requests.max_context_length() || max_len > std::numeric_limits<std::int32_t>::max())
    throw std::invalid_argument("DSA sequence lengths exceed request-table capacity or are not positive");
  for (std::int64_t i = 0; i < b.batch_size; ++i) {
    const auto row = b.req_pool_indices_cpu[i];
    if (row < 0 || row > requests.size()) throw std::invalid_argument("DSA request row exceeds pool capacity");
    if (draft_extend && row && b.seq_lens_cpu[i] < width_spec)
      throw std::invalid_argument("DSA draft-extend sequence must include every candidate KV row");
  }
  const bool updating = bool(replay);
  auto m = updating ? std::move(replay) : std::make_shared<DsaAttentionMetadata>();
  m->max_seq_len_k = full_context ? requests.max_context_length() : max_len;
  if (updating && fused) {
    update_fused_graph_metadata(*fused, pool, requests, *m, b, topk);
    return m;
  }
  auto& ix = m->indexer;
  const auto width = full_context ? requests.max_context_length() : max_len;
  auto page_table = requests.req_to_token().slice(1, 0, width)
      .index_select(0, b.req_pool_indices.to(at::kLong)).to(at::kInt);
  if (updating) {
    // A graph metadata update refreshes captured buffers, rather than
    // rebuilding constant query vectors and copying a new metadata object.
    if (speculative)
      ix.page_table_1.view({b.batch_size, width_spec, width}).copy_(page_table.unsqueeze(1));
    else
      ix.page_table_1.copy_(page_table);
    at::floor_divide_out(ix.real_page_table,
        ix.page_table_1.slice(1, 0, width, d.index_page_size()), d.index_page_size());
    at::floor_divide_out(ix.pooled_real_page_table,
        ix.real_page_table.slice(1, 0, ix.real_page_table.size(1), d.index_kpool), d.index_kpool);
  } else {
    ix.page_table_1 = std::move(page_table);
    // The attention table addresses latent tokens. The indexer additionally
    // reads 64-token physical page ids, independent of logical allocator pages.
    ix.real_page_table = at::floor_divide(
        ix.page_table_1.slice(1, 0, width, d.index_page_size()), d.index_page_size()).to(at::kInt);
    ix.pooled_real_page_table = at::floor_divide(
        ix.real_page_table.slice(1, 0, ix.real_page_table.size(1), d.index_kpool), d.index_kpool).contiguous();
  }
  if (speculative) {
    // seq_lens is the prefix before target verify; draft-extend-v2 already
    // includes all candidate KV rows. Repeat page tables once per query before
    // the pooled-MQA dispatch.
    if (!updating) {
      ix.page_table_1 = at::repeat_interleave(ix.page_table_1, width_spec, 0);
      ix.real_page_table = at::repeat_interleave(ix.real_page_table, width_spec, 0);
      ix.pooled_real_page_table = at::repeat_interleave(ix.pooled_real_page_table, width_spec, 0);
    }
    const auto start = b.seq_lens.to(at::kInt) - (draft_extend ? width_spec : 0);
    if (updating) {
      auto expanded = m->expanded_seq_lens.view({b.batch_size, width_spec});
      // The per-query offsets are constant for this mode/width bucket.
      at::add_out(expanded, start.unsqueeze(1),
          m->cu_seqlens_q.narrow(0, 1, width_spec).unsqueeze(0));
    } else {
      m->expanded_seq_lens = (start.unsqueeze(1) +
          at::arange(1, width_spec + 1, start.options())).reshape({-1});
      ix.query_to_batch = at::repeat_interleave(at::arange(b.batch_size, start.options()), width_spec);
    }
    // Draft extend keeps graph padding (seq_len < width) at zero: negative
    // lengths would be interpreted as uint32 by pooled top-k.
    if (draft_extend) m->expanded_seq_lens.clamp_min_(0);
  } else if (is_decode(b.forward_mode)) {
    if (updating) m->expanded_seq_lens.copy_(b.seq_lens);
    else {
      m->expanded_seq_lens = b.seq_lens.to(at::kInt);
      ix.query_to_batch = at::arange(b.batch_size, b.seq_lens.options().dtype(at::kInt));
    }
  } else {
    if (!b.extend_seq_lens_cpu || b.extend_seq_lens_cpu->size() != b.batch_size ||
        b.extend_seq_lens.numel() != b.batch_size)
      throw std::invalid_argument("DSA extend metadata requires query lengths");
    // Build these vectors on-device: pageable CPU tensors followed by blocking
    // to(device) would drain the stream before the prefill can launch.
    const auto options = b.seq_lens.options().dtype(at::kInt);
    std::vector<at::Tensor> expanded, query_to_batch, k_start;
    std::int64_t k_offset = 0;
    for (std::int64_t i = 0; i < b.batch_size; ++i) {
      const auto q_len = (*b.extend_seq_lens_cpu)[i];
      if (q_len <= 0 || q_len > b.seq_lens_cpu[i])
        throw std::invalid_argument("DSA extend query length exceeds its sequence");
      expanded.push_back(at::arange(b.seq_lens_cpu[i] - q_len + 1,
          b.seq_lens_cpu[i] + 1, options));
      query_to_batch.push_back(at::full({q_len}, i, options));
      if (!pooled(d)) k_start.push_back(at::full({q_len}, k_offset, options));
      k_offset += b.seq_lens_cpu[i];
    }
    m->expanded_seq_lens = at::cat(expanded);
    ix.query_to_batch = at::cat(query_to_batch);
    ix.extend_cu_seqlens_q = cumulative(b.extend_seq_lens.to(at::kInt));
    if (pooled(d)) {
      ix.extend_plan = make_kpool_cpu_plan(b.seq_lens_cpu, *b.extend_seq_lens_cpu,
          b.req_pool_indices_cpu, d.index_kpool, d.index_page_size());
    } else {
      // _cal_indexer_k_start_end: keys of request i occupy rows
      // [sum(seq_lens[:i]), +seq_lens[i]) of the gathered ragged index keys.
      ix.k_start = at::cat(k_start);
      ix.k_end = ix.k_start + m->expanded_seq_lens;
      ix.ragged_k_rows = k_offset;
      ix.max_seq_len = max_len;
    }
  }
  if (updating) {
    at::floor_divide_out(ix.pooled_seq_lens, m->expanded_seq_lens, d.index_kpool);
    ix.seq_lens_int32.copy_(b.seq_lens);
  } else {
    ix.pooled_seq_lens = at::floor_divide(m->expanded_seq_lens, d.index_kpool);
    ix.seq_lens_int32 = b.seq_lens.to(at::kInt);
  }
  ix.expanded_seq_lens = m->expanded_seq_lens;
  ix.pooled_context_lens = ix.pooled_seq_lens.view({-1, 1});
  const auto full_tokens = ix.pooled_seq_lens * d.index_kpool;
  auto cache_lens = full_tokens.clamp_max(topk) + m->expanded_seq_lens - full_tokens;
  if (updating) {
    m->cache_seqlens_int32.copy_(cache_lens);
    auto cumulative_lens = m->cu_seqlens_k.narrow(0, 1, cache_lens.numel());
    at::cumsum_out(cumulative_lens, m->cache_seqlens_int32, 0, at::kInt);
  } else {
    m->cache_seqlens_int32 = std::move(cache_lens);
    m->cu_seqlens_k = cumulative(m->cache_seqlens_int32);
    m->cu_seqlens_q = at::arange(m->expanded_seq_lens.numel() + 1, m->expanded_seq_lens.options());
  }
  return m;
}
void DsaAttentionBackend::update_fused_graph_metadata(const PackageKernels& kernels,
    const DSATokenToKVPool& pool, const RequestToTokenPool& requests,
    DsaAttentionMetadata& m, const ForwardBatch& b, std::int64_t topk) {
  const auto& d = pool.descriptor();
  const bool verify = is_target_verify(b.forward_mode);
  const bool extend = is_draft_extend_v2(b.forward_mode);
  const auto n = (verify || extend) ? dsa_speculative_width(b) : 1;
  const auto rows = b.batch_size * n, width = m.indexer.page_table_1.size(1);
  auto& ix = m.indexer;
  // Scan bounds: a data-independent grid, with traversal bounded by live device
  // lengths, not the full context allocation.
  const auto splits = std::max<std::int64_t>(1, std::min<std::int64_t>(
      (width + 127) / 128, 8192 / (verify ? rows : b.batch_size)));
  const auto block = [](std::int64_t size, std::int64_t floor) {
    std::int64_t result = 1;
    while (result < size) result *= 2;
    return std::max(result, floor);
  };
  if (!m.full_cache_seqlens.defined()) {
    m.full_cache_seqlens = at::empty({b.batch_size}, b.seq_lens.options().dtype(at::kInt));
    m.full_cu_seqlens_k = at::empty({b.batch_size + 1}, m.full_cache_seqlens.options());
    if (extend) m.static_extend_seq_lens = at::full({b.batch_size}, n, m.full_cache_seqlens.options());
  }
  TritonLaunchArgs args;
  args.pointer(b.seq_lens);
  if (extend) args.pointer(m.static_extend_seq_lens);
  args.pointer(b.req_pool_indices).pointer(requests.req_to_token())
      .pointer((verify || extend) ? m.full_cache_seqlens : m.expanded_seq_lens)
      .pointer(m.full_cu_seqlens_k).pointer(ix.page_table_1);
  if (verify || extend) args.pointer(m.expanded_seq_lens);
  args.pointer(m.cache_seqlens_int32).pointer(m.cu_seqlens_k).pointer(ix.real_page_table);
  if (verify) args.pointer(ix.page_table_1);  // unused optional context-lens output
  args.constexpr_int(b.seq_lens.stride(0));
  if (extend) args.constexpr_int(m.static_extend_seq_lens.stride(0));
  args.constexpr_int(b.req_pool_indices.stride(0))
      .constexpr_int(requests.req_to_token().stride(0))
      .constexpr_int(requests.req_to_token().stride(1))
      .integer(ix.page_table_1.stride(0), false).constexpr_int(ix.page_table_1.stride(1))
      .integer(ix.real_page_table.stride(0), false).constexpr_int(ix.real_page_table.stride(1));
  if (verify) args.constexpr_int(0).constexpr_int(0);  // no paged_mqa_ctx_lens output
  args.integer(b.batch_size, false);
  if (extend) args.integer(rows, false);
  args.integer(width, false).integer(splits, false)
      .constexpr_int(topk).constexpr_int(d.index_kpool).constexpr_int(d.index_page_size());
  if (verify) args.constexpr_int(n);
  args.constexpr_bool(true);  // physical page table
  if (verify) args.constexpr_bool(false);  // optional context-lens output
  args.constexpr_bool(true);  // wide page table
  if (extend) args.constexpr_bool(true);  // fixed-width draft extend
  args.constexpr_int(block(b.batch_size, 64));
  if (verify || extend) args.constexpr_int(block(rows, 512));
  if (extend) args.constexpr_int(block(n, 1));
  args.constexpr_int(128);
  const std::string module = verify ? "verify._fused_dsa_target_verify_metadata_kpool_kernel" :
      extend ? "draft_extend._fused_dsa_draft_extend_metadata_kpool_kernel" :
      "decode._fused_dsa_decode_metadata_kpool_kernel";
  kernels.launch_triton("sglang.kernels.ops.attention.dsa.kpool_metadata." + module, args,
      "{'num_warps': 4, 'debug': False, 'instrumentation_mode': ''}",
      {static_cast<std::uint32_t>(1 + (verify ? rows : b.batch_size) * splits), 1, 1},
      reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream(b.seq_lens.get_device()).stream()));
  // Derived pooled tables remain bounded by pooled_seq_lens. Stale page-table
  // tails are deliberately retained; only the live prefixes are consumed.
  at::floor_divide_out(ix.pooled_real_page_table,
      ix.real_page_table.slice(1, 0, ix.real_page_table.size(1), d.index_kpool), d.index_kpool);
  if (!verify && !extend)
    at::floor_divide_out(ix.pooled_seq_lens, m.expanded_seq_lens, d.index_kpool);
  ix.seq_lens_int32.copy_(b.seq_lens);
}
void DsaAttentionBackend::init_cuda_graph_state(std::int64_t bs, std::int64_t) {
  if (bs <= 0) throw std::invalid_argument("DSA graph batch capacity must be positive");
  graph_max_bs_ = bs; graphs_.clear();
  graph_page_table_1_ = graph_real_page_table_ = graph_pooled_real_page_table_ = at::Tensor();
}
void DsaAttentionBackend::init_forward_metadata_out_graph(ForwardBatch& b, bool capture) {
  const bool graph = capture || b.can_run_decode_cuda_graph;
  const bool speculative = is_target_verify(b.forward_mode) || is_draft_extend_v2(b.forward_mode);
  const auto* spec = is_draft_extend_v2(b.forward_mode)
      ? dynamic_cast<const DsaSpecInput*>(b.spec_info.get()) : nullptr;
  const auto width = dsa_speculative_width(b);
  if (graph && ((!is_decode(b.forward_mode) && !speculative) || b.batch_size > graph_max_bs_))
    throw std::invalid_argument("DSA graph metadata requires initialized decode/verify/draft-extend buckets");
  const auto graph_key = std::make_tuple(b.forward_mode, b.batch_size, width);
  auto found = graph ? graphs_.find(graph_key) : graphs_.end();
  auto m = build_metadata_impl(pool_, requests_, b, options_.index_topk, graph,
      found == graphs_.end() ? nullptr : found->second,
      fused_kpool_metadata_ ? &kernels_ : nullptr);
  if (b.forward_mode == ForwardMode::EXTEND) {
    const auto& d = pool_.descriptor();
    if (pooled(d))
      m->indexer.device_extend_plan = make_kpool_extend_plan(kernels_, m->indexer.extend_plan,
          m->indexer.real_page_table, m->expanded_seq_lens, d.index_kpool, d.index_page_size());
    const auto rows = pooled(d) ? m->indexer.device_extend_plan->ragged_total_k_rows
                                : m->indexer.ragged_k_rows;
    if (indexer_ops_ && rows) {
      if (!ragged_key_.defined() || ragged_key_.size(0) < rows) {
        ragged_key_ = at::empty({rows, d.index_head_dim}, b.seq_lens.options().dtype(at::kByte));
        ragged_scale_ = at::empty({rows}, b.seq_lens.options().dtype(at::kFloat));
      }
      m->indexer.ragged_key = ragged_key_.narrow(0, 0, rows);
      m->indexer.ragged_scale = ragged_scale_.narrow(0, 0, rows);
    }
    // set_dsa_prefill_impl: ordinary, unsharded dense prefill.
    // Piecewise/breakable capture forces MLA even for short sequences.
    m->use_mha = options_.supports_mha_one_shot && b.prefill_cuda_graph_num_tokens == 0 &&
        !BreakableCudaGraph::active() &&
        *std::max_element(b.seq_lens_cpu.begin(), b.seq_lens_cpu.end()) <= options_.dense_prefill_kv_len_threshold &&
        std::accumulate(b.seq_lens_cpu.begin(), b.seq_lens_cpu.end(), std::int64_t{0}) <= options_.max_kv_chunk_capacity;
    if (m->use_mha) {
      m->dense_cu_seqlens_q = m->indexer.extend_cu_seqlens_q;
      m->dense_cu_seqlens_k = cumulative(m->indexer.seq_lens_int32);
      m->max_seq_len_q = *std::max_element(b.extend_seq_lens_cpu->begin(), b.extend_seq_lens_cpu->end());
      m->max_seq_len_k = *std::max_element(b.seq_lens_cpu.begin(), b.seq_lens_cpu.end());
      // forward_normal_prepare only rereads the cache when any row has a
      // prefix. Reading unprefixed FP8 rows would quantize live BF16 KV.
      const bool has_prefix = !std::equal(b.seq_lens_cpu.begin(), b.seq_lens_cpu.end(),
          b.extend_seq_lens_cpu->begin());
      if (has_prefix) {
        std::vector<at::Tensor> indices;
        for (std::int64_t i = 0; i < b.batch_size; ++i)
          indices.push_back(m->indexer.page_table_1[i].narrow(0, 0, b.seq_lens_cpu[i]));
        m->mha_one_shot_kv_indices = at::cat(indices).to(at::kLong);
      }
    }
  }
  if (graph) {
    auto& stable = graphs_[graph_key];
    // Graph metadata lazily creates a bucket for either hook.
    // CudaGraphRunner prepares replay metadata before on-demand capture,
    // and may capture the same shape again after invalidation. Keep the
    // existing allocations alive in both cases.
    if (!stable) {
      stable = m;
      // Rows of the shared tables; replay refreshes their live prefixes.
      const auto share = [](at::Tensor& shared, at::Tensor& table) {
        if (!shared.defined() || shared.size(0) < table.size(0) ||
            shared.sizes().slice(1) != table.sizes().slice(1) ||
            shared.scalar_type() != table.scalar_type())
          shared = at::empty(table.sizes(), table.options());
        auto rows = shared.narrow(0, 0, table.size(0));
        rows.copy_(table);
        table = rows;
      };
      share(graph_page_table_1_, stable->indexer.page_table_1);
      share(graph_real_page_table_, stable->indexer.real_page_table);
      share(graph_pooled_real_page_table_, stable->indexer.pooled_real_page_table);
    }
    m = stable;
    if (fused_kpool_metadata_ && found == graphs_.end())
      update_fused_graph_metadata(kernels_, pool_, requests_, *m, b, options_.index_topk);
  }
  if (speculative && pooled(pool_.descriptor())) {
    auto& ix = m->indexer;
    const bool extend = is_draft_extend_v2(b.forward_mode);
    if (extend && (!spec->num_accept_tokens.defined() ||
        spec->num_accept_tokens.device() != b.device || spec->num_accept_tokens.scalar_type() != at::kInt ||
        spec->num_accept_tokens.sizes() != at::IntArrayRef({b.batch_size}) ||
        !spec->num_accept_tokens.is_contiguous()))
      throw std::invalid_argument("DSA draft-extend-v2 requires device int32 accepted counts including bonus tokens");
    if (!ix.write_plan)
      ix.write_plan = make_kpool_write_plan(b.batch_size, width,
          pool_.descriptor().index_kpool, b.device, extend);
    update_kpool_write_plan(kernels_, *ix.write_plan,
        b.seq_lens.to(at::kInt) - (extend ? width : 0),
        b.req_pool_indices.to(at::kLong), ix.real_page_table, pool_.descriptor().index_kpool,
        extend ? spec->num_accept_tokens : at::Tensor());
    // The plan owns these addresses across graph replay. Its per-query
    // lengths drive paged MQA, top-k and the always-selected unfinished tail.
    ix.pooled_seq_lens = ix.write_plan->pool_seqlens_per_q;
    ix.pooled_context_lens = ix.pooled_seq_lens.view({-1, 1});
  }
  if (indexer_ops_ && (is_decode(b.forward_mode) || speculative)) {
    auto& ix = m->indexer;
    // Update at the captured addresses once per forward, before any layer
    // consumes either schedule. Small-batch top-k plans have unused bytes; keep
    // the early return rather than reading them.
    ix.pooled_schedule = kernels_.deep_gemm().get_paged_mqa_logits_metadata(
        ix.pooled_context_lens.clamp_min(1), ix.pooled_schedule);
    ix.pooled_topk_plan = indexer_ops_->plan(ix.pooled_seq_lens, ix.pooled_topk_plan);
  } else if (indexer_ops_ && !pooled(pool_.descriptor()) && b.forward_mode == ForwardMode::EXTEND) {
    // _build_topk_v2_plan covers packed PAGED extend too: an extend whose
    // expanded rows equal its requests dispatches to the paged v2 top-k.
    m->indexer.pooled_topk_plan = indexer_ops_->plan(m->indexer.pooled_seq_lens);
  }
  if (flashinfer_mla_) {
    m->use_fp8_k_scale = true;
    if (!m->use_mha) {
      const auto rows = m->cache_seqlens_int32.numel();
      if (!graph && eager_mla_rows_ == rows) m->sparse_mla_plan = eager_mla_plan_;
      if (!m->sparse_mla_plan)
        m->sparse_mla_plan = std::make_shared<FlashInferSparseMla::Plan>(flashinfer_mla_->plan(rows));
      if (!graph) {
        eager_mla_plan_ = m->sparse_mla_plan;
        eager_mla_rows_ = rows;
      }
      flashinfer_mla_->update(*m->sparse_mla_plan, m->cache_seqlens_int32);
    }
  }
  forward_metadata = m;
}
IndexerMetadata* DsaAttentionBackend::get_indexer_metadata(std::int64_t id, ForwardBatch&) {
  (void)pool_.get_key_buffer(id);  // reject layers absent from the compact pool
  auto* m = dynamic_cast<DsaAttentionMetadata*>(forward_metadata.get());
  if (!m) throw std::logic_error("DSA indexer metadata has not been initialized");
  return &m->indexer;
}
at::Tensor DsaAttentionBackend::run(const at::Tensor& q, const at::Tensor& k,
    const at::Tensor& v, const RadixAttention& layer, ForwardBatch& b,
    bool save, const AttentionForwardArgs* args) {
  const auto* input = dynamic_cast<const DsaAttentionForwardArgs*>(args);
  const auto* m = dynamic_cast<const DsaAttentionMetadata*>(forward_metadata.get());
  const auto& d = pool_.descriptor();
  if (!m) throw std::invalid_argument("DSA forward requires prepared A1 metadata");
  if (m->use_mha) {
    (void)pool_.get_key_buffer(layer.layer_id);
    // The standard MHA path passes physical Q/K/V through to varlen: cumulative
    // lengths delimit live rows, while MLP-sync may leave trailing storage.
    // Requiring equality here rejects ordinary padded DP prefill.
    if (b.forward_mode != ForwardMode::EXTEND || save || !q.defined() || !k.defined() || !v.defined() ||
        layer.is_cross_attention || layer.attn_type != AttentionType::DECODER ||
        layer.pos_encoding_mode != "NONE" || layer.sliding_window_size != -1 ||
        layer.logit_cap != 0 || layer.tp_q_head_num != options_.local_heads || layer.tp_q_head_num <= 1 ||
        layer.tp_k_head_num != layer.tp_q_head_num || layer.tp_v_head_num != layer.tp_q_head_num ||
        q.device() != b.seq_lens.device() || k.device() != q.device() || v.device() != q.device() ||
        q.scalar_type() != at::kBFloat16 || k.scalar_type() != at::kBFloat16 || v.scalar_type() != at::kBFloat16 ||
        q.numel() < m->expanded_seq_lens.numel() * layer.tp_q_head_num * layer.head_dim ||
        k.numel() < b.seq_lens_sum * layer.tp_k_head_num * layer.head_dim ||
        v.numel() < b.seq_lens_sum * layer.tp_v_head_num * layer.v_head_dim)
      throw std::invalid_argument("DSA MHA_ONE_SHOT requires packed BF16 causal Q and complete expanded per-head K/V; store latent KV in the model and pass save_kv_cache=false");
    if (ragged_)
      return ragged_->forward(q.view({-1, layer.tp_q_head_num, layer.head_dim}),
          k.view({-1, layer.tp_k_head_num, layer.head_dim}), v.view({-1, layer.tp_v_head_num, layer.v_head_dim}),
          m->indexer.seq_lens_int32, m->dense_cu_seqlens_q, m->dense_cu_seqlens_k,
          m->max_seq_len_q, m->max_seq_len_k, layer.scaling);
    return ops_->varlen(q.view({-1, layer.tp_q_head_num, layer.head_dim}),
        k.view({-1, layer.tp_k_head_num, layer.head_dim}), v.view({-1, layer.tp_v_head_num, layer.v_head_dim}),
        m->dense_cu_seqlens_q, m->dense_cu_seqlens_k, m->max_seq_len_q, m->max_seq_len_k, layer.scaling, {}, true);
  }
  if (!input || !input->topk_indices.defined())
    throw std::invalid_argument("DSA sparse forward requires prepared metadata and fused physical top-k indices");
  const auto latent = d.kv_lora_rank, rope = d.qk_rope_head_dim, heads = options_.local_heads;
  if ((!is_decode(b.forward_mode) && b.forward_mode != ForwardMode::EXTEND &&
       !is_target_verify(b.forward_mode) && !is_draft_extend_v2(b.forward_mode)) ||
      layer.is_cross_attention || layer.attn_type != AttentionType::DECODER ||
      layer.pos_encoding_mode != "NONE" || layer.sliding_window_size != -1 ||
      layer.logit_capping_method != "tanh" || layer.head_dim != latent + rope ||
      layer.v_head_dim != latent || layer.tp_k_head_num != 1 ||
      layer.tp_q_head_num != heads)
    throw std::invalid_argument("DSA backend requires absorbed causal latent attention (head_dim = kv_lora_rank + qk_rope_head_dim, v_head_dim = kv_lora_rank) with configured local heads");
  const auto& cache = pool_.get_key_buffer(layer.layer_id);
  const auto tokens = m->expanded_seq_lens.numel();
  // forward_absorb_core passes q_nope/q_rope separately; a merged row is the
  // already-concatenated query (BF16 pools, RoPE applied by the model).
  const bool split = input->q_rope.defined();
  const auto& q_rope = input->q_rope;
  const auto& k_rope = input->k_rope;
  const auto last_contiguous = [&](const at::Tensor& t, std::int64_t width) {
    return t.defined() && t.is_cuda() && t.device() == cache.device() &&
        t.scalar_type() == at::kBFloat16 && t.size(0) == tokens && t.size(-1) == width &&
        t.stride(-1) == 1;
  };
  if (!q.is_cuda() || q.device() != cache.device() || q.scalar_type() != at::kBFloat16 ||
      (q.dim() != 2 && q.dim() != 3) || q.size(0) != tokens ||
      q.numel() != tokens * heads * (split ? latent : latent + rope) ||
      (split ? (!rope || !last_contiguous(q_rope, rope) || q_rope.numel() != tokens * heads * rope ||
                (q.dim() == 3 ? q.stride(-1) != 1 : !q.is_contiguous()))
             : k_rope.defined()))
    throw std::invalid_argument("DSA query must match the prepared token count and local heads: BF16 "
        "[tokens, heads, kv_lora_rank] plus q_rope [tokens, heads, qk_rope_head_dim], or merged contiguous rows");
  if (rope && k.defined() && (!split || !last_contiguous(k_rope, rope) || k_rope.numel() != tokens * rope))
    throw std::invalid_argument("DSA RoPE latent K requires k_rope [tokens, (1,) qk_rope_head_dim] beside q_rope");
  if (input->cos_sin_cache.defined() && (d.dtype != at::kFloat8_e4m3fn || !split || !k.defined() ||
      input->cos_sin_cache.scalar_type() != at::kFloat || input->cos_sin_cache.dim() != 2 ||
      input->cos_sin_cache.size(1) != rope || !input->cos_sin_cache.is_contiguous() ||
      b.positions.numel() < tokens))
    throw std::invalid_argument("DSA fused RoPE quantization applies to raw FP8 pools with split q/k_rope, "
        "FP32 [positions, qk_rope_head_dim] cos/sin cache and batch positions");
  if (rope && d.dtype == at::kFloat8_e4m3fn && !split)
    throw std::invalid_argument("DSA FP8 RoPE path requires q_rope/k_rope (mla_quantize_*_for_fp8)");
  const auto& topk = input->topk_indices;
  if (topk.device() != q.device() || topk.scalar_type() != at::kInt ||
      topk.dim() != 2 || topk.size(0) != q.size(0) ||
      topk.size(1) != options_.index_topk + d.index_kpool - 1 || !topk.is_contiguous())
    throw std::invalid_argument("DSA fused top-k must be contiguous physical int32 [queries, index_topk + index_kpool - 1]");
  // The TRT-LLM path quantizes Q/K at unit scale on raw FP8 pools; with a
  // cos/sin cache RoPE and quantization fuse (mla_quantize_and_rope_for_fp8),
  // else each part is cast (mla_quantize_for_fp8_no_rope). BF16 merges q_nope
  // and q_rope (concat_mla_absorb_q_general). The pool casts NoPE latents to
  // its dtype; BF16 FA3 retains its original write path.
  at::Tensor query, key = k, key_rope = rope ? k_rope.reshape({tokens, rope}) : at::Tensor();
  if (trtllm_ && d.dtype == at::kFloat8_e4m3fn && rope && input->cos_sin_cache.defined()) {
    const auto fp8 = q.options().dtype(at::kFloat8_e4m3fn);
    query = at::empty({tokens, heads, latent + rope}, fp8);
    auto k_nope_out = at::empty({tokens, latent}, fp8), k_rope_out = at::empty({tokens, rope}, fp8);
    rope_quantize(kernels_, q_rope.view({tokens, heads, rope}), key_rope,
        q.view({tokens, heads, latent}), k.reshape({tokens, latent}),
        query.narrow(2, latent, rope), k_rope_out, query.narrow(2, 0, latent), k_nope_out,
        input->cos_sin_cache, b.positions.narrow(0, 0, tokens), input->is_neox, options_.use_gdc);
    key = k_nope_out; key_rope = k_rope_out;
  } else if (split) {
    query = at::cat({q.view({tokens, heads, latent}), q_rope.view({tokens, heads, rope})}, -1);
    if (trtllm_) query = query.to(d.dtype);
  } else {
    // Sparse MLA extend reads the absorbed query through its strides.
    query = q.reshape({tokens, heads, latent + rope});
    if (!flashinfer_mla_ || b.forward_mode != ForwardMode::EXTEND)
      query = contiguous_by_words(query);
    if (trtllm_) query = query.to(d.dtype);
  }
  const auto kv_scale = flashinfer_mla_
      ? std::optional(layer.k_scale_float.value_or(1.0)) : std::nullopt;
  if (k.defined() && save) {
    if (!v.defined()) throw std::invalid_argument("DSA cache write requires the MLA value argument");
    if (rope)
      pool_.set_mla_kv_buffer(kernels_, layer.layer_id, b.out_cache_loc, key, key_rope, options_.use_gdc);
    else
      pool_.set_mla_kv_buffer(kernels_, layer.layer_id, b.out_cache_loc,
          k, options_.use_gdc, kv_scale);
  }
  if (flashinfer_mla_)
    return flashinfer_mla_->forward(*m->sparse_mla_plan, query,
        cache, topk, layer.scaling, *kv_scale);
  // TRT-LLM seq_lens: pooled keys keep their tail-aware lengths; unpooled
  // decode passes the unclipped cache_seqlens_int32 and every prefill-shaped
  // mode the top-k-clipped dsa_cache_seqlens_int32.
  const auto& lengths = !pooled(d) && is_decode(b.forward_mode) ? m->expanded_seq_lens
                                                               : m->cache_seqlens_int32;
  if (trtllm_)
    return trtllm_->forward(query.view({tokens, heads, latent + rope}),
        cache.view({-1, 1, d.index_page_size(), d.kv_cache_dim()}), topk,
        lengths, m->max_seq_len_k, layer.scaling);
  // Pooled-tail dispatch is FA3 on Hopper. Invalid top-k columns are clamped
  // only for FA3; cache_seqlens excludes them.
  return ops_->mla_nope(query,
      cache.view({cache.size(0), 1, 1, d.kv_lora_rank}), topk.clamp_min(0),
      m->cache_seqlens_int32, m->cu_seqlens_q, m->cu_seqlens_k,
      layer.scaling, layer.logit_cap, 0);
}
at::Tensor DsaAttentionBackend::forward_decode(const at::Tensor& q, const at::Tensor& k,
    const at::Tensor& v, const RadixAttention& l, ForwardBatch& b, bool save,
    const AttentionForwardArgs* args) { return run(q, k, v, l, b, save, args); }
at::Tensor DsaAttentionBackend::forward_extend(const at::Tensor& q, const at::Tensor& k,
    const at::Tensor& v, const RadixAttention& l, ForwardBatch& b, bool save,
    const AttentionForwardArgs* args) {
  if (!BreakableCudaGraph::active()) return run(q, k, v, l, b, save, args);
  const auto* input = dynamic_cast<const DsaAttentionForwardArgs*>(args);
  if (!input || !input->topk_indices.defined())
    throw std::invalid_argument("DSA breakable attention requires physical top-k indices");
  const auto& d = pool_.descriptor();
  auto out = at::empty({q.size(0), options_.local_heads, d.kv_lora_rank}, q.options());
  // The eager break narrows real rows and reads the live forward context on
  // every replay.
  const bool has_k = k.defined(), has_v = v.defined();
  const auto empty = at::empty({0}, q.options());
  // RoPE parts are padded rows too; the cos/sin cache is a persistent buffer.
  const bool has_rope = input->q_rope.defined(), has_k_rope = input->k_rope.defined();
  const auto cos_sin = input->cos_sin_cache;
  const bool neox = input->is_neox;
  (void)BreakableCudaGraph::eager({q, has_k ? k : empty, has_v ? v : empty, input->topk_indices, out,
      has_rope ? input->q_rope : empty, has_k_rope ? input->k_rope : empty},
      [this, l, &b, save, has_k, has_v, has_rope, has_k_rope, cos_sin, neox](const auto& inputs) {
        const auto n = b.global_num_token_non_padded_cpu.value_or(b.extend_num_tokens.value_or(-1));
        if (b.forward_mode != ForwardMode::EXTEND || n < 0 || n > inputs[0].size(0) ||
            n > inputs[3].size(0) || (has_k && n > inputs[1].size(0)) ||
            (has_v && n > inputs[2].size(0)))
          throw std::invalid_argument("invalid DSA breakable attention token count or input rows");
        if (n == 0) {
          inputs[4].zero_();
          return BreakableCudaGraph::Tensors{};
        }
        const AttentionRealRowsScope real_rows(b, n);
        const auto* m = dynamic_cast<const DsaAttentionMetadata*>(forward_metadata.get());
        if (!m || m->use_mha)
          throw std::logic_error("DSA breakable prefill requires live MLA metadata");
        DsaAttentionForwardArgs live;
        live.topk_indices = inputs[3].narrow(0, 0, n);
        if (has_rope) live.q_rope = inputs[5].narrow(0, 0, n);
        if (has_k_rope) live.k_rope = inputs[6].narrow(0, 0, n);
        live.cos_sin_cache = cos_sin;
        live.is_neox = neox;
        auto result = run(inputs[0].narrow(0, 0, n),
            has_k ? inputs[1].narrow(0, 0, n) : at::Tensor(),
            has_v ? inputs[2].narrow(0, 0, n) : at::Tensor(), l, b, save, &live);
        inputs[4].narrow(0, 0, n).copy_(result);
        inputs[4].slice(0, n).zero_();
        return BreakableCudaGraph::Tensors{};
      }, /*defer_to_replay=*/true);
  return out;
}
void register_dsa_attention_backend(AttentionBackendRegistry& registry) {
  registry.register_backend("dsa", [](const AttentionBackendContext& context) {
    const auto& p = context.get<DsaAttentionBackendParameters>("dsa");
    return std::make_unique<DsaAttentionBackend>(p.pool, p.requests, p.kernels,
        p.ops, p.options, p.indexer_ops);
  });
}
}  // namespace qvac_grid
