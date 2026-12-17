#include "qvac_grid/layers/attention/flashattention_backend.h"
#include "qvac_grid/layers/radix_attention.h"
#include "qvac_grid/layers/attention/paged_attention_backend.h"
#include "qvac_grid/layers/attention/gated_full_attention.h"
#include "qvac_grid/layers/attention/kv_indices.h"
#include "qvac_grid/kernels/kv_cache_prefix.h"
#include "qvac_grid/utils/confidential_compute.h"
#include "qvac_grid/kernels/tvm_ffi_call.h"
#include <ATen/cuda/CUDAContext.h>

#include <algorithm>
#include <limits>

namespace qvac_grid {
namespace {
at::Tensor cumulative(const at::Tensor& lengths) {
  return at::cat({at::zeros({1}, lengths.options()), lengths.cumsum(0, at::kInt)});
}
at::Tensor stage_metadata(const at::Tensor& tensor, const at::Device& device,
                          at::ScalarType dtype) {
  auto source = tensor.to(dtype);
  if (source.device().is_cpu()) {
    auto snapshot = at::empty(source.sizes(), source.options()
        .pinned_memory(is_pin_memory_available(device)));
    snapshot.copy_(source);
    source = std::move(snapshot);
  }
  // Enqueue a snapshot without draining the preceding draft/verify forward.
  // LibTorch retains pinned staging until the copy completes; CC uses the
  // shared pageable-staging policy instead.
  return source.to(device, dtype, /*non_blocking=*/true);
}
}  // namespace
// Each speculative phase/bucket (decode, target_verify, draft_extend) retains
// independent FA metadata.
class FlashAttentionPlan final : public PagedAttentionPlan {
 public:
  FlashAttentionPlan(AttentionBackend& backend, bool graph)
      : PagedAttentionPlan(backend), graph(graph), metadata(std::make_shared<FlashAttentionMetadata>()) {}
  void plan(const at::Tensor&, const at::Tensor&, const at::Tensor&,
            std::int64_t, ForwardMode, std::optional<std::int64_t>) override {
    throw std::invalid_argument("fa3 planning requires request rows through init_forward_metadata");
  }
  void set_custom_mask(const at::Tensor& mask, const at::Tensor&) override {
    if (mask.defined())
      throw std::invalid_argument("fa3 speculative custom masks require top-k tree metadata, which is unsupported");
  }
  bool graph;
  std::shared_ptr<FlashAttentionMetadata> metadata;
  at::Tensor staged_qo;  // host copy of the query indptrs in metadata->cu_seqlens_q
 private:
  void bind_wrapper(FullAttentionBatch&) const override {
    backend().forward_metadata = metadata;
  }
};

std::unique_ptr<PagedAttentionPlan> FlashAttentionBackend::create_plan(bool graph) {
  return std::make_unique<FlashAttentionPlan>(*this, graph);
}

FlashAttentionBackend::FlashAttentionBackend(PagedAttentionKvPool& pool,
    std::map<std::int64_t, std::size_t> slots, std::shared_ptr<FlashAttentionOps> ops,
    std::int64_t heads, std::int64_t kv_heads, bool deterministic, bool has_softcap,
    const PackageKernels* kernels, at::Tensor req_to_token)
    : pool_(pool), req_to_token_(req_to_token.defined() ? std::move(req_to_token) : pool.state_to_token()),
      layer_slots_(std::move(slots)), ops_(std::move(ops)),
      heads_(heads), kv_heads_(kv_heads), num_splits_(deterministic ? 1 : 0),
      has_softcap_(has_softcap), kernels_(kernels) {
  if (!ops_ || layer_slots_.empty() || heads <= 0 || kv_heads <= 0 || heads % kv_heads)
    throw std::invalid_argument("fa3 requires kernels, MHA layer slots and valid local head counts");
  for (const auto& [id, slot] : layer_slots_) {
    const auto& cache = pool_.key_cache(slot);
    if (cache.dim() != 3 || cache.size(1) != kv_heads_ ||
        (cache.scalar_type() != at::kBFloat16 && cache.scalar_type() != at::kHalf &&
         cache.scalar_type() != at::kFloat8_e4m3fn))
      throw std::invalid_argument("fa3 backend requires BF16, FP16 or E4M3 MHA KV storage");
  }
  if (kernels) {
    const auto& cache = pool_.key_cache(layer_slots_.begin()->second);
    const auto bytes = kv_heads_ * pool_.head_dimension() * cache.element_size();
    std::int64_t threads = 32;
    if (bytes % threads == 0) {
      auto per_thread = bytes / threads;
      while (per_thread % 8 == 0 && 2 * per_thread >= 64) {
        threads *= 2;
        per_thread /= 2;
      }
    }
    const bool pdl = at::cuda::getDeviceProperties(cache.get_device())->major >= 9;
    const auto operation = "kvcache_" + std::to_string(bytes) + "_" +
        std::to_string(bytes) + "_" + std::to_string(threads) + (pdl ? "_true" : "_false");
    store_cache_ = kernels->tvm_function(operation, "store_cache");
  }
  // Speculative page tables and lengths are built on device from req_to_token,
  // so no CPU copy of the committed lengths is needed.
  needs_cpu_seq_lens = false;
}

void FlashAttentionBackend::init_cuda_graph_state(std::int64_t max_bs, std::int64_t) {
  if (max_bs <= 0) throw std::invalid_argument("fa3 CUDA graph batch capacity must be positive");
  graph_max_bs_ = max_bs;
  graph_metadata_.clear();
}

std::shared_ptr<FlashAttentionMetadata> FlashAttentionBackend::build_metadata(
    PagedAttentionKvPool& pool, const ForwardBatch& b, const at::Tensor& req_to_token) {
  if (!is_decode_or_idle(b.forward_mode) && b.forward_mode != ForwardMode::EXTEND &&
      b.forward_mode != ForwardMode::MIXED && b.forward_mode != ForwardMode::TARGET_VERIFY &&
      b.forward_mode != ForwardMode::DRAFT_EXTEND_V2)
    throw std::invalid_argument("fa3 metadata does not support forward mode " +
        std::string(to_string(b.forward_mode)));
  if (b.batch_size <= 0 || b.seq_lens_cpu.size() != static_cast<std::size_t>(b.batch_size))
    throw std::invalid_argument("fa3 requires nonempty batch and CPU sequence lengths");
  if (*std::min_element(b.seq_lens_cpu.begin(), b.seq_lens_cpu.end()) < 1)
    throw std::invalid_argument("fa3 requires positive sequence lengths");
  const auto max_k = *std::max_element(b.seq_lens_cpu.begin(), b.seq_lens_cpu.end());
  const auto& table = req_to_token.defined() ? req_to_token : pool.state_to_token();
  // A verify near the context end reads past it, into the row's headroom.
  if (max_k > table.size(1) || max_k > std::numeric_limits<std::int32_t>::max())
    throw std::invalid_argument("fa3 sequence length exceeds request row capacity");
  auto m = std::make_shared<FlashAttentionMetadata>();
  m->max_seq_len_k = max_k;
  m->cache_seqlens_int32 = b.seq_lens.to(at::kInt);
  m->cu_seqlens_k = cumulative(m->cache_seqlens_int32);
  if (is_decode_or_idle(b.forward_mode)) {
    m->cu_seqlens_q = at::arange(b.batch_size + 1, m->cache_seqlens_int32.options());
  } else {
    if (!b.extend_seq_lens_cpu || b.extend_seq_lens_cpu->size() != b.batch_size)
      throw std::invalid_argument("fa3 extend requires CPU query lengths");
    m->max_seq_len_q = *std::max_element(b.extend_seq_lens_cpu->begin(), b.extend_seq_lens_cpu->end());
    m->cu_seqlens_q = cumulative(b.extend_seq_lens.to(at::kInt));
  }
  m->page_table = create_flashattention_page_table(table, b.req_pool_indices, max_k, pool.page_size());
  return m;
}

void FlashAttentionBackend::init_forward_metadata_out_graph(ForwardBatch& b, bool capture) {
  if (b.spec_info) {
    const auto* spec = dynamic_cast<const PagedAttentionSpecInput*>(b.spec_info.get());
    auto* plan = spec ? dynamic_cast<FlashAttentionPlan*>(spec->plan.get()) : nullptr;
    // Paged KV (page_size > 1, e.g. a DFLASH draft on a DSA target's pages)
    // uses the strided page table.
    if (!plan || &plan->backend() != this || !spec->req_pool_indices.defined())
      throw std::invalid_argument("fa3 speculation requires its own plan and request rows");
    if (spec->kv_lens.defined()) {
      init_device_speculative_metadata(*spec, *plan, b);
      return;
    }
    if (spec->qo.device().is_cuda() || spec->kv.device().is_cuda() ||
        spec->qo.scalar_type() != at::kInt || spec->kv.scalar_type() != at::kInt ||
        spec->qo.dim() != 1 || spec->kv.dim() != 1 || spec->kv.numel() < 2 ||
        spec->qo.numel() != spec->kv.numel() ||
        spec->req_pool_indices.numel() + 1 != spec->kv.numel())
      throw std::invalid_argument("fa3 speculation requires CPU int32 query/KV indptrs and one request index per row");
    ForwardBatch prepared;
    prepared.forward_mode = b.forward_mode;
    prepared.batch_size = spec->kv.numel() - 1;
    // Host indptrs already carry seq_lens + draft step / verify width, or
    // the committed draft-extend length. No device-to-host copy is needed.
    const auto host_lengths = spec->kv.slice(0, 1) - spec->kv.slice(0, 0, -1);
    prepared.seq_lens = stage_metadata(host_lengths, req_to_token_.device(), at::kInt);
    for (std::int64_t row = 0; row < prepared.batch_size; ++row)
      prepared.seq_lens_cpu.push_back(host_lengths.data_ptr<std::int32_t>()[row]);
    prepared.req_pool_indices = stage_metadata(spec->req_pool_indices, req_to_token_.device(), at::kLong);
    const auto queries = spec->qo.slice(0, 1) - spec->qo.slice(0, 0, -1);
    prepared.extend_seq_lens_cpu.emplace();
    for (std::int64_t row = 0; row < prepared.batch_size; ++row)
      prepared.extend_seq_lens_cpu->push_back(queries.data_ptr<std::int32_t>()[row]);
    prepared.extend_seq_lens = stage_metadata(queries, req_to_token_.device(), at::kInt);
    auto next = build_metadata(pool_, prepared, req_to_token_);
    if (plan->graph) {
      next->page_table = create_flashattention_page_table(req_to_token_,
          prepared.req_pool_indices, pool_.max_context_length(), pool_.page_size());
      next->max_seq_len_k = pool_.max_context_length();
    }
    auto& stable = *plan->metadata;
    const auto update = [](at::Tensor& dst, const at::Tensor& src) {
      if (!dst.defined()) dst = src;
      else {
        if (dst.sizes() != src.sizes()) throw std::invalid_argument("fa3 speculative graph metadata shape changed");
        dst.copy_(src);
      }
    };
    if (!plan->graph) stable = *next;
    else {
      update(stable.cache_seqlens_int32, next->cache_seqlens_int32);
      update(stable.cu_seqlens_q, next->cu_seqlens_q);
      update(stable.cu_seqlens_k, next->cu_seqlens_k);
      update(stable.page_table, next->page_table);
      stable.max_seq_len_q = next->max_seq_len_q;
      stable.max_seq_len_k = next->max_seq_len_k;
    }
    forward_metadata = plan->metadata;
    return;
  }
  const bool graph = capture || b.can_run_decode_cuda_graph;
  if (graph) {
    if (!is_decode(b.forward_mode) || b.batch_size <= 0 || b.batch_size > graph_max_bs_)
      throw std::invalid_argument("fa3 CUDA graph metadata supports initialized ordinary decode buckets only");
    if (!kernels_)
      throw std::invalid_argument("fa3 decode graph metadata requires packaged Triton kernels");
    if (b.seq_lens_cpu.size() != static_cast<std::size_t>(b.batch_size) ||
        *std::min_element(b.seq_lens_cpu.begin(), b.seq_lens_cpu.end()) < 1 ||
        *std::max_element(b.seq_lens_cpu.begin(), b.seq_lens_cpu.end()) > pool_.max_context_length())
      throw std::invalid_argument("fa3 decode graph requires CPU lengths within KV pool capacity");
    auto& stable = graph_metadata_[b.batch_size];
    if (capture) {
      stable = std::make_shared<FlashAttentionMetadata>();
      auto options = b.seq_lens.options().dtype(at::kInt);
      stable->cache_seqlens_int32 = at::zeros({b.batch_size}, options);
      stable->cu_seqlens_q = at::arange(b.batch_size + 1, options);
      stable->cu_seqlens_k = at::zeros({b.batch_size + 1}, options);
      stable->page_table = at::zeros({b.batch_size,
          (pool_.max_context_length() + pool_.page_size() - 1) / pool_.page_size()}, options);
    }
    if (!stable) throw std::invalid_argument("fa3 decode graph bucket has not been captured");
    update_flashattention_decode_metadata(*kernels_, req_to_token_, b.req_pool_indices,
        b.seq_lens, stable->cache_seqlens_int32, stable->cu_seqlens_k,
        stable->page_table, pool_.page_size());
    // Ordinary MHA replay has no CPU length copy (needs_cpu_seq_lens=False),
    // so its scheduler uses max_context_len. Capture alone uses the
    // length-one fill. A live CPU maximum here changes SplitKV rounding and
    // can change token IDs.
    stable->max_seq_len_k = capture
        ? *std::max_element(b.seq_lens_cpu.begin(), b.seq_lens_cpu.end())
        : pool_.max_context_length();
    auto scheduler = ops_->scheduler_metadata(b.batch_size, stable->max_seq_len_k,
        heads_, kv_heads_, pool_.head_dimension(),
        pool_.key_cache(layer_slots_.begin()->second).scalar_type(),
        stable->cache_seqlens_int32, stable->cu_seqlens_q, pool_.page_size(), has_softcap_, num_splits_);
    if (capture) stable->scheduler_metadata = scheduler;
    else {
      if (stable->scheduler_metadata.sizes() != scheduler.sizes())
        throw std::logic_error("fa3 decode scheduler metadata shape changed after capture");
      stable->scheduler_metadata.copy_(scheduler);
    }
    forward_metadata = stable;
    return;
  }
  forward_metadata = build_metadata(pool_, b, req_to_token_);
  if (is_decode(b.forward_mode)) {
    auto& m = static_cast<FlashAttentionMetadata&>(*forward_metadata);
    m.scheduler_metadata = ops_->scheduler_metadata(b.batch_size, m.max_seq_len_k,
        heads_, kv_heads_, pool_.head_dimension(),
        pool_.key_cache(layer_slots_.begin()->second).scalar_type(),
        m.cache_seqlens_int32, m.cu_seqlens_q, pool_.page_size(), has_softcap_, num_splits_);
  }
}

// Sync-free speculative metadata: per-row KV lengths stay on device. Graph
// plans update their persistent bucket storage with the fused decode-metadata
// kernel (normal_decode_set_metadata); eager plans gather a page table bounded
// by the context or, for TARGET_VERIFY, by the batch's existing host lengths.
// Neither copies a length from the device, so no sync occurs.
void FlashAttentionBackend::init_device_speculative_metadata(
    const PagedAttentionSpecInput& spec, FlashAttentionPlan& plan, const ForwardBatch& b) {
  const auto& qo = spec.qo;
  const auto rows = qo.numel() - 1;
  if (qo.device().is_cuda() || qo.scalar_type() != at::kInt || qo.dim() != 1 || rows < 1 ||
      !spec.kv_lens.is_cuda() || spec.kv_lens.scalar_type() != at::kLong ||
      spec.kv_lens.dim() != 1 || spec.kv_lens.numel() != rows ||
      !spec.req_pool_indices.is_cuda() || spec.req_pool_indices.scalar_type() != at::kLong ||
      spec.req_pool_indices.numel() != rows)
    throw std::invalid_argument("fa3 device speculation requires CPU int32 query indptrs and device int64 lengths/request rows");
  const auto qo_host = qo.contiguous();
  const auto* q = qo_host.data_ptr<std::int32_t>();
  std::int64_t max_q = 0;
  for (std::int64_t row = 0; row < rows; ++row) max_q = std::max<std::int64_t>(max_q, q[row + 1] - q[row]);
  const auto pages = (pool_.max_context_length() + pool_.page_size() - 1) / pool_.page_size();
  auto& stable = *plan.metadata;
  // Eager metadata: the bound is the host lengths when the batch carries them,
  // else max_context_len; TARGET_VERIFY (top-k 1) adds the verify width and
  // slices req_to_token to it. The page-table width sets FA3's split heuristic,
  // so it is part of the numerics.
  auto max_k = pool_.max_context_length();
  if (!plan.graph && b.forward_mode == ForwardMode::TARGET_VERIFY && !b.seq_lens_cpu.empty())
    max_k = *std::max_element(b.seq_lens_cpu.begin(), b.seq_lens_cpu.end()) + max_q;
  if (!plan.graph) {
    stable = FlashAttentionMetadata{};
    stable.cache_seqlens_int32 = spec.kv_lens.to(at::kInt);
    stable.cu_seqlens_k = cumulative(stable.cache_seqlens_int32);
    stable.cu_seqlens_q = stage_metadata(qo_host, req_to_token_.device(), at::kInt);
    stable.page_table = create_flashattention_page_table(req_to_token_, spec.req_pool_indices,
        std::min(max_k, req_to_token_.size(1)), pool_.page_size());
  } else {
    if (!kernels_)
      throw std::invalid_argument("fa3 speculative graph metadata requires packaged Triton kernels");
    if (!stable.cache_seqlens_int32.defined()) {
      const auto options = req_to_token_.options().dtype(at::kInt);
      stable.cache_seqlens_int32 = at::zeros({rows}, options);
      stable.cu_seqlens_k = at::zeros({rows + 1}, options);
      stable.page_table = at::zeros({rows, pages}, options);
    } else if (stable.cache_seqlens_int32.numel() != rows || stable.page_table.size(1) != pages) {
      throw std::invalid_argument("fa3 speculative graph metadata shape changed");
    }
    // cu_seqlens_q is fixed per bucket and phase; restage only if it moves.
    if (!plan.staged_qo.defined() || !at::equal(plan.staged_qo, qo_host)) {
      const auto staged = stage_metadata(qo_host, req_to_token_.device(), at::kInt);
      if (!stable.cu_seqlens_q.defined()) stable.cu_seqlens_q = staged;
      else stable.cu_seqlens_q.copy_(staged);
      plan.staged_qo = qo_host.clone();
    }
    update_flashattention_decode_metadata(*kernels_, req_to_token_, spec.req_pool_indices,
        spec.kv_lens, stable.cache_seqlens_int32, stable.cu_seqlens_k, stable.page_table,
        pool_.page_size());
  }
  stable.max_seq_len_q = max_q;
  stable.max_seq_len_k = plan.graph ? pool_.max_context_length() : max_k;
  forward_metadata = plan.metadata;
}

// Ordinary decode scheduling is refreshed before replay.
void FlashAttentionBackend::init_forward_metadata_in_graph(ForwardBatch&) {}

at::Tensor FlashAttentionBackend::run(const at::Tensor& q, const at::Tensor& k,
    const at::Tensor& v, const RadixAttention& layer, ForwardBatch& b, bool save,
    const AttentionForwardArgs* args) {
  if (layer.is_cross_attention || layer.pos_encoding_mode != "NONE" ||
      layer.head_dim != pool_.head_dimension() || layer.v_head_dim != layer.head_dim ||
      layer.tp_q_head_num != heads_ || layer.tp_k_head_num != kv_heads_ ||
      layer.logit_capping_method != "tanh" ||
      layer.attn_type == AttentionType::DECODER_BIDIRECTIONAL)
    throw std::invalid_argument("fa3 backend requires ordinary MHA without cross-attention");
  if (!forward_metadata) throw std::logic_error("fa3 forward metadata has not been initialized");
  const auto slot = layer_slots_.at(layer.layer_id);
  auto output = b.attn_output;
  auto locations = b.out_cache_loc;
  if (args) {
    // The shared gated-attention layer supplies graph-pinned output storage
    // and KV locations through this contract. Metadata remains backend-owned.
    const auto* paged = dynamic_cast<const PagedAttentionForwardArgs*>(args);
    if (!paged || !paged->batch || !paged->output.defined())
      throw std::invalid_argument("fa3 requires paged attention forward arguments with output storage");
    const auto same_cache = [this](const at::Tensor& supplied, const at::Tensor& owned) {
      // Model layers expose the same storage as [pages, page_size, heads,
      // dim]; the pool stores [tokens, heads, dim]. Require one of these
      // exact contiguous layouts, retaining the allocation identity check.
      const auto paged_shape = owned.view(
          {-1, pool_.page_size(), kv_heads_, pool_.head_dimension()});
      return supplied.defined() && supplied.device() == owned.device() &&
          supplied.scalar_type() == owned.scalar_type() &&
          supplied.data_ptr() == owned.data_ptr() &&
          ((supplied.sizes() == owned.sizes() && supplied.strides() == owned.strides()) ||
           (supplied.sizes() == paged_shape.sizes() &&
            supplied.strides() == paged_shape.strides()));
    };
    if (!same_cache(paged->key_cache, pool_.key_cache(slot)) ||
        !same_cache(paged->value_cache, pool_.value_cache(slot)))
      throw std::invalid_argument("fa3 forward KV buffers do not match the registered layer pool");
    output = paged->output;
    locations = paged->batch->out_cache_loc;
    if (output.dim() != 3 || output.size(0) < q.size(0) ||
        output.size(1) != heads_ || output.size(2) != layer.v_head_dim)
      throw std::invalid_argument("fa3 paged output must cover queries with local head dimensions");
    // Padded prefill rows flow through the captured output projection; zero
    // only them. The kernel overwrites every real row.
    if (!is_decode(b.forward_mode) && output.size(0) > q.size(0))
      output.narrow(0, q.size(0), output.size(0) - q.size(0)).zero_();
    output = output.narrow(0, 0, q.size(0));
  }
  const auto& key_cache = pool_.key_cache(slot);
  const bool fp8 = key_cache.scalar_type() == at::kFloat8_e4m3fn;
  if (k.defined() && save) {
    if (!store_cache_) throw std::invalid_argument("fa3 KV writes require a packaged store_cache kernel");
    const auto& key = pool_.key_cache(slot);
    const auto& value = pool_.value_cache(slot);
    const auto width = kv_heads_ * pool_.head_dimension();
    auto stored_k = fp8 ? quantize_e4m3_cache_row(k, layer.k_scale) : k;
    auto stored_v = fp8 ? quantize_e4m3_cache_row(v, layer.v_scale) : v;
    tvm_ffi_call(store_cache_, q.device(), stored_k.reshape({-1, width}).view(at::kByte),
        stored_v.reshape({-1, width}).view(at::kByte),
        key.view(at::kByte).reshape({key.size(0), -1}),
        value.view(at::kByte).reshape({value.size(0), -1}),
        locations, key.size(0), std::int64_t{0});
  }
  const auto& m = static_cast<const FlashAttentionMetadata&>(*forward_metadata);
  const auto causal = layer.attn_type == AttentionType::DECODER;
  const auto left = layer.sliding_window_size;
  const auto right = left >= 0 ? (causal ? 0 : left) : -1;
  auto key = pool_.key_cache(slot).view({-1, pool_.page_size(), kv_heads_, layer.head_dim});
  auto value = pool_.value_cache(slot).view({-1, pool_.page_size(), kv_heads_, layer.v_head_dim});
  auto query = fp8 ? quantize_e4m3_cache_row(q) : q;
  const auto descale = [&](const at::Tensor& scale) -> at::Tensor {
    if (!fp8 || !scale.defined()) return {};
    return scale.expand({m.cu_seqlens_q.numel() - 1, kv_heads_});
  };
  return ops_->paged(query.contiguous().view({-1, heads_, layer.head_dim}), key, value,
      m.page_table, m.cache_seqlens_int32, m.cu_seqlens_q,
      is_decode(b.forward_mode) ? at::Tensor{} : m.cu_seqlens_k,
      m.max_seq_len_q, layer.scaling, causal, left, right, layer.logit_cap, num_splits_,
      left < 0 && causal ? m.scheduler_metadata : at::Tensor{},
      output.defined() ? output.view({-1, heads_, layer.v_head_dim}) : at::Tensor{},
      descale(layer.k_scale), descale(layer.v_scale))
      .view({-1, heads_ * layer.v_head_dim});
}

at::Tensor FlashAttentionBackend::forward_decode(const at::Tensor& q, const at::Tensor& k,
    const at::Tensor& v, const RadixAttention& l, ForwardBatch& b, bool save,
    const AttentionForwardArgs* args) { return run(q, k, v, l, b, save, args); }
at::Tensor FlashAttentionBackend::forward_extend(const at::Tensor& q, const at::Tensor& k,
    const at::Tensor& v, const RadixAttention& l, ForwardBatch& b, bool save,
    const AttentionForwardArgs* args) { return run(q, k, v, l, b, save, args); }

void register_flashattention_backend(AttentionBackendRegistry& registry) {
  registry.register_backend("fa3", [](const AttentionBackendContext& context) {
    const auto& p = context.get<FlashAttentionBackendParameters>("fa3");
    auto selection = p.selection;
    const auto& record = [&]() -> const KernelArtifactRecord& {
      try {
        return resolve_fa3_artifact(p.package.manifest(), selection);
      } catch (const std::exception& error) {
        throw std::invalid_argument("--attention-backend fa3 (or prefill/decode override): " +
                                    std::string(error.what()));
      }
    }();
    auto ops = std::make_shared<FlashAttentionOps>(p.package.load_c10_dispatcher(record));
    return std::make_unique<FlashAttentionBackend>(p.pool, p.layer_slots, ops, p.heads,
        p.kv_heads, p.deterministic, p.has_softcap, &p.kernels, p.req_to_token);
  });
}

}  // namespace qvac_grid
