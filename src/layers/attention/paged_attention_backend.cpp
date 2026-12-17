#include "qvac_grid/layers/attention/paged_attention_backend.h"
#include "qvac_grid/layers/attention/attention_registry.h"
#include "qvac_grid/layers/attention/gated_full_attention.h"
#include "qvac_grid/layers/radix_attention.h"
#include "qvac_grid/kernels/tvm_ffi_call.h"
#include "qvac_grid/model_executor/runtime_options.h"
#include "qvac_grid/speculative/spec_input.h"
#include "qvac_grid/layers/attention/kv_indices.h"
#include "qvac_grid/mem_cache/paged_attention_kv_pool.h"
#include "qvac_grid/utils/host_tensor.h"
#include <c10/cuda/CUDAStream.h>

#include <limits>
#include <algorithm>

namespace qvac_grid {
FullAttentionBatch prepared_paged_verify_attention(const ForwardBatch& batch,
    AttentionBackend& backend, const at::Tensor& req_to_token,
    const PackageKernels& kernels) {
  const auto spec = std::dynamic_pointer_cast<PagedAttentionSpecInput>(batch.spec_info);
  TORCH_CHECK(is_target_verify(batch.forward_mode) && batch.forward_metadata_ready &&
      spec && spec->plan && spec->uniform_verify_tokens() > 0,
      "uniform verify requires runner-prepared paged metadata");
  FullAttentionBatch result;
  result.backend = &backend;
  result.extend_mode = ForwardMode::TARGET_VERIFY;
  result.num_tokens = batch.num_tokens();
  result.positions = batch.mrope_positions.defined() ? batch.mrope_positions : batch.positions;
  result.out_cache_loc = batch.out_cache_loc;
  // FA3 owns device page tables. CSR backends bind the CSR their metadata
  // init built from the request rows (outside any captured graph).
  spec->plan->bind(result);
  TORCH_CHECK(!spec->plan->backend().needs_cpu_seq_lens || (result.qo_indptr.defined() &&
      result.kv_indptr.defined() && result.kv_indices.defined() && result.kv_last_page_len.defined()),
      "CSR verify requires its backend-planned indices");
  (void)req_to_token; (void)kernels;
  return result;
}
void register_paged_attention_backends(AttentionBackendRegistry& registry) {
  registry.register_backend("flashinfer", [](const AttentionBackendContext& context) {
    const auto& p = context.get<PagedAttentionBackendParameters>("flashinfer");
    return std::make_unique<FlashInferAttnBackend>(p.kernels, p.geometry, p.kv_pool, p.layer_slots);
  });
  registry.register_backend("triton", [](const AttentionBackendContext& context) {
    const auto& p = context.get<PagedAttentionBackendParameters>("triton");
    if (p.geometry.sliding_window_size)
      throw std::invalid_argument("triton attention for sliding-window layers is not implemented natively");
    return std::make_unique<TritonAttnBackend>(p.kernels, p.geometry, p.kv_pool, p.layer_slots);
  });
}
PagedAttentionBackend::PagedAttentionBackend(const PackageKernels& kernels,
    PagedAttentionGeometry geometry, PagedAttentionKvPool* kv_pool,
    std::map<std::int64_t, std::size_t> layer_slots)
    : kernels_(kernels), geometry_(std::move(geometry)), kv_pool_(kv_pool),
      layer_slots_(std::move(layer_slots)) {
  if ((kv_pool_ == nullptr) != layer_slots_.empty())
    throw std::invalid_argument("backend-owned paged KV requires a pool and its layer slots");
  if (geometry_.sliding_window_size) {
    // Sliding-window dispatch plans a window wrapper and, for full-attention
    // layers, a full wrapper. Only window layers are supported.
    if (*geometry_.sliding_window_size < 0 || geometry_.swa_module.empty())
      throw std::invalid_argument("sliding-window paged attention requires a window and its packaged SWA module");
    if (geometry_.has_full_attention_layers)
      throw std::invalid_argument("paged attention with sliding-window and full-attention layers "
          "(FlashInfer two-wrapper dispatch) is not implemented natively");
    if (geometry_.page_size != 1 || !geometry_.req_to_token.defined())
      throw std::invalid_argument("sliding-window paged attention requires page-size-one request mapping");
  }
}
void PagedAttentionPlan::bind(FullAttentionBatch& batch) const {
  // A target batch already names its hybrid wrapper. A draft batch without
  // a wrapper dispatches directly through this plan's owning backend.
  if (!batch.backend) batch.backend = &backend();
  bind_wrapper(batch);
  if (csr.kv_indices.defined()) {
    batch.qo_indptr = csr.qo_indptr;
    batch.kv_indptr = csr.kv_indptr;
    batch.kv_indices = csr.kv_indices;
    batch.kv_last_page_len = csr.kv_last_page_len;
  }
}
FullAttentionBatch speculative_full_attention_batch(
    const ForwardBatch& forward, AttentionBackend& backend) {
  const auto* spec = dynamic_cast<const TreeSpecInput*>(forward.spec_info.get());
  if (!is_target_verify(forward.forward_mode) || !forward.forward_metadata_ready ||
      !spec || !spec->is_verify_input() || !spec->attn_args.kv_indices.defined())
    throw std::invalid_argument("target verify requires runner-planned speculative attention metadata");
  FullAttentionBatch batch;
  batch.backend = &backend;
  batch.extend_mode = forward.forward_mode;
  batch.num_tokens = forward.num_tokens();
  batch.positions = forward.positions;
  batch.out_cache_loc = forward.out_cache_loc;
  batch.qo_indptr = spec->attn_args.qo_indptr;
  batch.kv_indptr = spec->attn_args.kv_indptr;
  batch.kv_indices = spec->attn_args.kv_indices;
  batch.kv_last_page_len = at::ones({forward.batch_size}, forward.seq_lens.options().dtype(at::kInt));
  auto* full = &backend;
  if (auto* hybrid = dynamic_cast<HybridLinearAttnBackend*>(full))
    full = &hybrid->full_attention_backend();
  if (auto* split = dynamic_cast<HybridAttnBackend*>(full))
    full = &split->select_backend(forward.forward_mode);
  if (auto* paged = dynamic_cast<PagedAttentionBackend*>(full))
    paged->active_plan().bind(batch);
  return batch;
}
namespace {
class FlashInferPlan final : public PagedAttentionPlan {
 public:
  FlashInferPlan(AttentionBackend& backend, const PackageKernels& kernels, const PagedAttentionGeometry& g, bool graph)
      : PagedAttentionPlan(backend), wrapper_(kernels, g.module, g.device, g.heads, g.kv_heads, g.head_dim,
                 g.page_size, graph, g.swa_module) {}
  void plan(const at::Tensor& qo, const at::Tensor& kv, const at::Tensor& last,
            std::int64_t tokens, ForwardMode mode,
            std::optional<std::int64_t> hint) override {
    std::int64_t uniform_q_len = 0;
#if QVAC_GRID_FLASHINFER_PREFILL_FIXED_UNIFORM_Q_LEN
    uniform_q_len = hint ? *hint : paged_attention_verify_q_len(qo, mode);
#else
    (void)hint;
#endif
    wrapper_.plan(qo, kv, last, tokens, mode, uniform_q_len);
  }
  void plan_window(const at::Tensor& qo, const at::Tensor& kv, const at::Tensor& last,
                   std::int64_t tokens, ForwardMode mode,
                   std::optional<std::int64_t> hint, std::int64_t window_left) override {
    std::int64_t uniform_q_len = 0;
#if QVAC_GRID_FLASHINFER_PREFILL_FIXED_UNIFORM_Q_LEN
    uniform_q_len = hint ? *hint : paged_attention_verify_q_len(qo, mode);
#else
    (void)hint;
#endif
    wrapper_.plan(qo, kv, last, tokens, mode, uniform_q_len, window_left);
  }
  [[nodiscard]] std::int64_t window_left() const override { return wrapper_.window_left(); }
  void bind_wrapper(FullAttentionBatch& batch) const override {
    batch.flashinfer = &wrapper_; batch.triton = nullptr;
  }
  void set_custom_mask(const at::Tensor& mask, const at::Tensor& indptr) override {
    wrapper_.set_custom_mask(mask, indptr);
  }
 private:
  FlashInferPagedAttention wrapper_;
};
class TritonPlan final : public PagedAttentionPlan {
 public:
  TritonPlan(AttentionBackend& backend, const PackageKernels& kernels, const PagedAttentionGeometry& g)
      : PagedAttentionPlan(backend), wrapper_(kernels, g.heads, g.kv_heads, g.head_dim) {
    if (g.page_size != 1) throw std::invalid_argument("Triton attention requires page size 1");
  }
  void plan(const at::Tensor& qo, const at::Tensor& kv, const at::Tensor&,
            std::int64_t, ForwardMode mode, std::optional<std::int64_t>) override {
    wrapper_.plan(qo, kv, is_decode(mode));
  }
  void bind_wrapper(FullAttentionBatch& batch) const override {
    batch.triton = &wrapper_; batch.flashinfer = nullptr;
  }
 private:
  TritonPagedAttention wrapper_;
};
}  // namespace

std::unique_ptr<PagedAttentionPlan> FlashInferAttnBackend::create_plan(bool graph) {
  return std::make_unique<FlashInferPlan>(*this, kernels_, geometry_, graph);
}
std::unique_ptr<PagedAttentionPlan> TritonAttnBackend::create_plan(bool) {
  return std::make_unique<TritonPlan>(*this, kernels_, geometry_);
}

void PagedAttentionBackend::init_cuda_graph_state(std::int64_t max_bs,
                                                 std::int64_t max_tokens) {
  if (max_bs <= 0 || max_tokens < max_bs)
    throw std::invalid_argument("paged attention graph capacity is invalid");
  max_graph_batch_ = max_bs;
}

const PagedAttentionPlan& PagedAttentionBackend::active_plan() const {
  const auto* plan = dynamic_cast<const PagedAttentionPlan*>(forward_metadata.get());
  if (!plan) throw std::logic_error("paged attention metadata is not initialized");
  return *plan;
}

std::int64_t paged_attention_verify_q_len(const at::Tensor& qo, ForwardMode mode) {
  if (!is_target_verify(mode)) return 0;
  if (!qo.defined() || !qo.device().is_cpu() || qo.dim() != 1 || qo.numel() < 2 ||
      (qo.scalar_type() != at::kInt && qo.scalar_type() != at::kLong))
    throw std::invalid_argument("EAGLE verify planning requires host query indptrs");
  const auto host = qo.to(at::kLong).contiguous();
  const auto* ptr = host.const_data_ptr<std::int64_t>();
  const auto width = ptr[1];
  if (ptr[0] != 0 || width <= 0)
    throw std::invalid_argument("EAGLE verify planning requires positive uniform query lengths");
  for (std::int64_t i = 1; i < host.numel(); ++i)
    if (ptr[i] < ptr[i - 1] || ptr[i] - ptr[i - 1] != width)
      throw std::invalid_argument("compacted EAGLE verify query lengths are not supported");
  return width;
}

PagedAttentionIndptr paged_attention_indptr(const ForwardBatch& batch, std::int64_t page_size) {
  if (page_size <= 0 || page_size > std::numeric_limits<std::int32_t>::max())
    throw std::invalid_argument("paged attention page size is invalid");
  const bool decode = is_decode(batch.forward_mode);
  const auto* spec = dynamic_cast<const TreeSpecInput*>(batch.spec_info.get());
  const bool verify = is_target_verify(batch.forward_mode) && spec && spec->is_verify_input();
  if (!decode && !verify && (!is_extend(batch.forward_mode) || is_target_verify(batch.forward_mode)))
    throw std::invalid_argument("paged attention metadata requires decode or extend");
  if (batch.batch_size <= 0 || batch.seq_lens_cpu.size() != batch.batch_size ||
      (!decode && !verify && (!batch.extend_seq_lens_cpu ||
                   batch.extend_seq_lens_cpu->size() != batch.batch_size)))
    throw std::invalid_argument("paged attention requires CPU sequence lengths");
  std::vector<std::int32_t> qo{0}, kv{0}, last;
  for (std::int64_t row = 0; row < batch.batch_size; ++row) {
    const auto query = decode ? 1 : verify ? spec->num_tokens_per_req()
                                         : batch.extend_seq_lens_cpu->at(row);
    const auto prefix = batch.seq_lens_cpu[row];
    if (verify && (query <= 0 || prefix < 0 ||
        prefix > std::numeric_limits<std::int32_t>::max() - query))
      throw std::invalid_argument("verify sequence lengths exceed int32 indptr capacity");
    const auto length = prefix + (verify ? query : 0);
    const auto pages = length / page_size + (length % page_size != 0);
    if (query < 0 || length < query ||
        pages > std::numeric_limits<std::int32_t>::max() - kv.back() ||
        query > std::numeric_limits<std::int32_t>::max() - qo.back())
      throw std::invalid_argument("paged attention sequence lengths exceed int32 indptr capacity");
    qo.push_back(qo.back() + query);
    kv.push_back(kv.back() + pages);
    last.push_back(length == 0 ? 0 : (length - 1) % page_size + 1);
  }
  return {at::tensor(qo, at::kInt), at::tensor(kv, at::kInt),
          at::tensor(last, at::kInt), qo.back()};
}

WindowRead window_read(const at::Tensor& seq_lens, const at::Tensor& prefix_lens,
                       std::int64_t window, bool prefix_only) {
  if (!seq_lens.defined() || !prefix_lens.defined() || seq_lens.sizes() != prefix_lens.sizes() ||
      window < 0)
    throw std::invalid_argument("window read requires matching sequence/prefix lengths and a window");
  if (prefix_only) {
    auto start = at::clamp_min(prefix_lens - window, 0);
    return {start, prefix_lens - start, window, -1};
  }
  auto lens = at::minimum(seq_lens, seq_lens - prefix_lens + window);
  return {seq_lens - lens, lens, window, window};
}

at::Tensor padded_uniform_verify_host_indptr(const at::Tensor& kv,
    std::int64_t rows, std::int64_t fill) {
  if (!kv.defined() || !kv.device().is_cpu() || kv.dim() != 1 || kv.numel() < 2 ||
      kv.numel() - 1 > rows || fill < 0)
    throw std::invalid_argument("uniform verify padding requires live host KV indptrs within the graph rows");
  const auto live = kv.to(at::kLong).contiguous();
  const auto* in = live.const_data_ptr<std::int64_t>();
  auto out = at::empty({rows + 1}, at::TensorOptions().dtype(at::kInt));
  auto* ptr = out.data_ptr<std::int32_t>();
  std::int64_t total = 0;
  ptr[0] = 0;
  for (std::int64_t row = 0; row < rows; ++row) {
    const auto length = row + 1 < live.numel() ? in[row + 1] - in[row] : fill;
    if (length < 0 || total > std::numeric_limits<std::int32_t>::max() - length)
      throw std::invalid_argument("uniform verify host KV bounds exceed int32 indptr capacity");
    total += length;
    ptr[row + 1] = static_cast<std::int32_t>(total);
  }
  return out;
}

// Uniform verify metadata (DFlashVerifyInput, no mask): the device CSR from
// the request rows and device KV lengths, then the wrapper plan. An eager plan
// reads the exact device lengths back; a captured bucket plans from the staged
// host bounds at replay.
void PagedAttentionBackend::plan_uniform_verify(const ForwardBatch& batch,
    const PagedAttentionSpecInput& spec) {
  if (geometry_.page_size != 1 || !geometry_.req_to_token.defined())
    throw std::invalid_argument("uniform verify CSR requires page-size-one request mapping");
  const auto rows = spec.kv_lens.numel();
  if (rows <= 0 || spec.req_pool_indices.numel() != rows || !spec.qo.defined() ||
      !spec.qo.device().is_cpu() || spec.qo.numel() != rows + 1)
    throw std::invalid_argument("uniform verify requires host query indptrs and one request row per KV length");
  auto& plan = *spec.plan;
  auto& csr = plan.csr;
  const auto options = at::TensorOptions().device(spec.kv_lens.device()).dtype(at::kInt);
  const bool graph = batch.can_run_decode_cuda_graph;
  // Sliding window: one window_read for the window wrapper. The query block
  // (width) sits inside each row's KV length; the kernel masks each query to
  // its own window (window_left).
  const auto& window = geometry_.sliding_window_size;
  at::Tensor read_lens = spec.kv_lens, read_start;
  std::int64_t window_left = -1;
  if (window) {
    const auto read = window_read(spec.kv_lens, spec.kv_lens - spec.uniform_verify_tokens(),
                                  *window, false);
    read_lens = read.lens;
    read_start = read.start;
    window_left = read.window_left;
  }
  at::Tensor kv_host;
  if (graph && spec.kv.defined() && !window) {
    kv_host = spec.kv.to(at::kInt).contiguous();
  } else if (window && spec.full_window_rows > 0) {
    // The values the readback below would return: a full window plus the query
    // block for every live row, the fill length for graph padding.
    const auto width = spec.uniform_verify_tokens();
    const auto padded = std::min(get_cuda_graph_seq_len_fill_value(), *window) + width;
    kv_host = at::empty({rows + 1}, at::TensorOptions().dtype(at::kInt));
    auto* indptr = kv_host.data_ptr<std::int32_t>();
    indptr[0] = 0;
    for (std::int64_t row = 0; row < rows; ++row)
      indptr[row + 1] = indptr[row] + static_cast<std::int32_t>(
          row < spec.full_window_rows ? *window + width : padded);
  } else {
    // plan() reads the device indptrs back; sliding-window dispatch does so
    // for graph replays too, without the staged host bounds.
    kv_host = at::zeros({rows + 1}, at::TensorOptions().dtype(at::kInt));
    kv_host.narrow(0, 1, rows).copy_(at::cumsum(read_lens.to(at::kCPU), 0));
  }
  if (kv_host.numel() != rows + 1)
    throw std::invalid_argument("uniform verify host KV indptrs do not match the request rows");
  if (graph) {
    const auto capacity = rows * geometry_.req_to_token.size(1);
    if (!csr.kv_indices.defined()) {
      csr.qo_indptr = at::empty({rows + 1}, options);
      csr.kv_indptr = at::empty({rows + 1}, options);
      csr.kv_indices = at::empty({capacity}, options.dtype(index_dtype()));
      csr.kv_last_page_len = at::ones({rows}, options);
    }
    if (csr.kv_indptr.numel() != rows + 1)
      throw std::invalid_argument("uniform verify graph plan was captured for another batch size");
  } else {
    // An eager plan sizes kv_indices by the exact KV total.
    csr.qo_indptr = at::empty({rows + 1}, options);
    csr.kv_indptr = at::empty({rows + 1}, options);
    csr.kv_indices = at::empty({kv_host[-1].item<std::int64_t>()}, options.dtype(index_dtype()));
    csr.kv_last_page_len = at::ones({rows}, options);
  }
  // Pinned: a pageable upload would wait for the verify still on this stream.
  const auto qo_host = spec.qo.to(at::kInt).contiguous();
  copy_host_values(csr.qo_indptr, std::vector<std::int32_t>(qo_host.const_data_ptr<std::int32_t>(),
      qo_host.const_data_ptr<std::int32_t>() + qo_host.numel()), at::kInt);
  create_kv_indptr(read_lens, csr.kv_indptr);
  create_flashinfer_kv_indices(kernels_, geometry_.req_to_token, spec.req_pool_indices,
      read_lens, csr.kv_indptr, csr.kv_indices, read_start,
      kv_host.is_cpu() ? kv_host[-1].item<std::int64_t>() : -1);
  const auto last = at::ones({rows}, at::TensorOptions().dtype(at::kInt));
  if (window)
    plan.plan_window(spec.qo, kv_host, last, spec.tokens, batch.forward_mode,
                     spec.plan_uniform_q_len, window_left);
  else
    plan.plan(spec.qo, kv_host, last, spec.tokens, batch.forward_mode, spec.plan_uniform_q_len);
}

void init_speculative_attention_metadata(const std::shared_ptr<PagedAttentionPlan>& plan,
    const at::Tensor& qo, const at::Tensor& kv, const at::Tensor& last,
    std::int64_t tokens, ForwardMode mode, const at::Tensor& req_pool_indices) {
  if (!plan) throw std::invalid_argument("speculative attention plan is missing");
  auto spec = std::make_shared<PagedAttentionSpecInput>();
  spec->plan = plan; spec->qo = qo; spec->kv = kv; spec->last = last; spec->tokens = tokens;
  spec->req_pool_indices = req_pool_indices;
  ForwardBatch batch;
  batch.forward_mode = mode;
  batch.spec_info = std::move(spec);
  plan->backend().init_forward_metadata(batch);
}

void init_speculative_device_attention_metadata(const std::shared_ptr<PagedAttentionPlan>& plan,
    const at::Tensor& qo, const at::Tensor& kv_lens, std::int64_t tokens,
    ForwardMode mode, const at::Tensor& req_pool_indices) {
  if (!plan) throw std::invalid_argument("speculative attention plan is missing");
  if (plan->backend().needs_cpu_seq_lens)
    throw std::invalid_argument("speculative attention backend requires host KV indptrs");
  auto spec = std::make_shared<PagedAttentionSpecInput>();
  spec->plan = plan; spec->qo = qo; spec->kv_lens = kv_lens; spec->tokens = tokens;
  spec->req_pool_indices = req_pool_indices;
  ForwardBatch batch;
  batch.forward_mode = mode;
  batch.spec_info = std::move(spec);
  plan->backend().init_forward_metadata(batch);
}

void PagedAttentionBackend::init_forward_metadata_out_graph(ForwardBatch& batch, bool) {
  if (auto* spec = dynamic_cast<TreeSpecInput*>(batch.spec_info.get());
      spec && spec->is_verify_input() && is_target_verify(batch.forward_mode)) {
    if (geometry_.page_size != 1 || !geometry_.req_to_token.defined())
      throw std::invalid_argument("speculative verify requires page-size-one target request mapping");
    const auto host = paged_attention_indptr(batch, geometry_.page_size);
    spec->attn_args = spec->generate_attn_arg_prefill(batch.req_pool_indices,
        batch.seq_lens, batch.seq_lens_sum,
        [this](const auto& rows, const auto& lengths, const auto& indptr, const auto& out) {
          create_flashinfer_kv_indices(kernels_, geometry_.req_to_token,
              rows, lengths, indptr, out);
        });
    auto* slot = &eager_verify_;
    if (batch.can_run_decode_cuda_graph) {
      if (batch.batch_size > max_graph_batch_)
        throw std::invalid_argument("verify batch exceeds initialized graph capacity");
      slot = &verify_graph_plans_[batch.batch_size];
    }
    if (!*slot) *slot = create_plan(batch.can_run_decode_cuda_graph);
    const auto packed = flashinfer_pack_custom_mask(kernels_, spec->attn_args.custom_mask,
        host.qo, host.kv);
    if (batch.can_run_decode_cuda_graph) {
      // A captured verify graph preallocates its CSR and packed mask.
      // Replanning must update their contents without changing addresses read
      // by the captured kernels. Ordinary decode plans retain their own state.
      auto& storage = verify_graph_buffers_[batch.batch_size];
      const auto width = spec->num_tokens_per_req();
      if (!storage.kv_indices.defined()) {
        const auto capacity = batch.batch_size * geometry_.req_to_token.size(1);
        storage.width = width;
        storage.kv_indices = at::empty({capacity}, spec->attn_args.kv_indices.options());
        storage.kv_indptr = at::empty_like(spec->attn_args.kv_indptr);
        storage.qo_indptr = at::empty_like(spec->attn_args.qo_indptr);
        storage.packed_mask = at::empty(
            {batch.batch_size * ((width * geometry_.req_to_token.size(1) + 7) / 8)},
            packed.packed.options());
        storage.mask_indptr = at::empty_like(packed.indptr);
      }
      if (storage.width != width || spec->attn_args.kv_indices.numel() > storage.kv_indices.numel() ||
          packed.packed.numel() > storage.packed_mask.numel())
        throw std::invalid_argument("target verify graph exceeds its captured width or context capacity");
      const auto stage = [](at::Tensor& buffer, at::Tensor& input) {
        auto view = buffer.narrow(0, 0, input.numel());
        view.copy_(input);
        input = buffer;
      };
      stage(storage.kv_indices, spec->attn_args.kv_indices);
      stage(storage.kv_indptr, spec->attn_args.kv_indptr);
      stage(storage.qo_indptr, spec->attn_args.qo_indptr);
      auto mask = packed.packed, indptr = packed.indptr;
      stage(storage.packed_mask, mask);
      stage(storage.mask_indptr, indptr);
      (*slot)->set_custom_mask(mask, indptr);
    } else {
      (*slot)->set_custom_mask(packed.packed, packed.indptr);
    }
    (*slot)->plan(host.qo, host.kv, host.last, host.tokens, batch.forward_mode);
    forward_metadata = *slot;
    return;
  }
  if (batch.spec_info) {
    const auto* spec = dynamic_cast<const PagedAttentionSpecInput*>(batch.spec_info.get());
    if (!spec || !spec->plan || &spec->plan->backend() != this)
      throw std::invalid_argument("paged attention requires its own speculative metadata plan");
    if (is_target_verify(batch.forward_mode) && spec->kv_lens.defined() &&
        spec->uniform_verify_tokens() > 0) {
      plan_uniform_verify(batch, *spec);
      forward_metadata = spec->plan;
      return;
    }
    if (geometry_.sliding_window_size)
      throw std::invalid_argument("sliding-window paged attention plans uniform verify inputs only");
    if (!spec->kv.defined())
      throw std::invalid_argument("paged attention planning requires host KV indptrs");
    spec->plan->plan(spec->qo, spec->kv, spec->last, spec->tokens, batch.forward_mode,
                     spec->plan_uniform_q_len);
    forward_metadata = spec->plan;
    return;
  }
  if (geometry_.sliding_window_size)
    throw std::invalid_argument("sliding-window paged attention plans uniform verify inputs only");
  const auto indptr = paged_attention_indptr(batch, geometry_.page_size);
  const bool decode = is_decode(batch.forward_mode);
  auto* slot = decode ? &eager_decode_ : &eager_prefill_;
  if (batch.can_run_decode_cuda_graph) {
    if (!decode || batch.batch_size > max_graph_batch_)
      throw std::invalid_argument("paged attention batch exceeds initialized graph capacity");
    slot = &graph_plans_[batch.batch_size];
  }
  if (!*slot) *slot = create_plan(batch.can_run_decode_cuda_graph ||
                                 (decode && !deterministic_inference()));
  (*slot)->plan(indptr.qo, indptr.kv, indptr.last, indptr.tokens, batch.forward_mode);
  forward_metadata = *slot;
}

at::Tensor PagedAttentionBackend::forward_decode(const at::Tensor& q,
    const at::Tensor& k, const at::Tensor& v, const RadixAttention& layer,
    ForwardBatch& batch, bool save, const AttentionForwardArgs* args) {
  return forward_extend(q, k, v, layer, batch, save, args);
}

at::Tensor PagedAttentionBackend::forward_extend(const at::Tensor& q,
    const at::Tensor& k, const at::Tensor& v, const RadixAttention& layer,
    ForwardBatch& forward, bool save, const AttentionForwardArgs* arguments) {
  if (!arguments && kv_pool_) {
    // Layers without forward arguments (draft models) use the backend-owned
    // pool and active plan.
    const auto slot = layer_slots_.find(layer.layer_id);
    if (slot == layer_slots_.end())
      throw std::invalid_argument("paged attention layer has no backend-owned KV slot");
    FullAttentionBatch metadata;
    metadata.backend = this;
    metadata.decode = is_decode(forward.forward_mode);
    metadata.extend_mode = forward.forward_mode;
    metadata.num_tokens = q.size(0);
    metadata.positions = forward.positions;
    metadata.out_cache_loc = forward.out_cache_loc;
    active_plan().bind(metadata);
    if (!metadata.kv_indices.defined())
      throw std::invalid_argument("backend-owned paged attention requires a planned CSR");
    PagedAttentionForwardArgs owned;
    owned.batch = &metadata;
    owned.kernels = &kernels_;
    const auto& key = kv_pool_->key_cache(slot->second);
    const auto& value = kv_pool_->value_cache(slot->second);
    owned.key_cache = key.view({-1, geometry_.page_size, layer.tp_k_head_num, layer.head_dim});
    owned.value_cache = value.view({-1, geometry_.page_size, layer.tp_v_head_num, layer.v_head_dim});
    owned.output = at::empty({q.size(0), layer.tp_q_head_num, layer.v_head_dim}, q.options());
    owned.sm_scale = layer.scaling;
    return forward_extend(q.contiguous().view({-1, layer.tp_q_head_num, layer.head_dim}),
        k, v, layer, forward, save, &owned)
        .view({-1, layer.tp_q_head_num * layer.v_head_dim});
  }
  const auto* args = dynamic_cast<const PagedAttentionForwardArgs*>(arguments);
  if (!args || !args->batch || !args->kernels)
    throw std::invalid_argument("paged attention requires KV buffers and forward metadata");
  const auto& batch = *args->batch;
  const auto& k_cache = args->key_cache;
  const auto& v_cache = args->value_cache;
  const auto real = q.size(0);
  const auto kv_size = layer.tp_k_head_num * layer.head_dim;
  if (save) {
    at::Tensor cache_k = k, cache_v = v;
    if (k_cache.scalar_type() == at::kFloat8_e4m3fn) {
      // set_kv_buffer's div_(scale). Dividing by a unit scale (a checkpoint
      // without KV scales) returns every BF16 value unchanged, so only the
      // FP8 cast runs.
      const bool unit_k = args->k_scale.defined() && args->k_scale_value == 1.0;
      const bool unit_v = args->v_scale.defined() && args->v_scale_value == 1.0;
      if (!unit_k) cache_k = cache_k / args->k_scale;
      if (!unit_v) cache_v = cache_v / args->v_scale;
      cache_k = cache_k.to(at::kFloat8_e4m3fn);
      cache_v = cache_v.to(at::kFloat8_e4m3fn);
    }
    const std::int64_t row_bytes = kv_size * cache_k.element_size();
    std::int64_t num_threads = 32;
    if (row_bytes % num_threads == 0) {
      std::int64_t k_bytes = row_bytes / num_threads, v_bytes = k_bytes;
      while (k_bytes % 8 == 0 && v_bytes % 8 == 0 && k_bytes + v_bytes >= 64) {
        num_threads *= 2; k_bytes /= 2; v_bytes /= 2;
      }
    }
    const std::string module = "kvcache_" + std::to_string(row_bytes) + "_" +
        std::to_string(row_bytes) + "_" + std::to_string(num_threads) + "_true";
    const auto k_rows = cache_k.reshape({real, kv_size}).view(at::kByte);
    const auto v_rows = cache_v.reshape({real, kv_size}).view(at::kByte);
    tvm_ffi_call(args->kernels->tvm_function(module, "store_cache"), q.device(), k_rows, v_rows,
        k_cache.view(at::kByte).reshape({k_cache.size(0), -1}),
        v_cache.view(at::kByte).reshape({v_cache.size(0), -1}), batch.out_cache_loc,
        static_cast<std::int64_t>(k_cache.size(0)), std::int64_t{0});
  }
  // Only padded prefill rows are cleared; run() overwrites every real row.
  const auto rows = args->output.size(0);
  if (!batch.decode && rows > real) args->output.narrow(0, real, rows - real).zero_();
  run(q, k, v, layer, *args);
  return args->output;
}

FlashInferAttnBackend::FlashInferAttnBackend(const PackageKernels& kernels,
    PagedAttentionGeometry geometry, PagedAttentionKvPool* kv_pool,
    std::map<std::int64_t, std::size_t> layer_slots)
    : PagedAttentionBackend(kernels, std::move(geometry), kv_pool, std::move(layer_slots)) {
  // Text prefill's BatchPrefillWithRaggedKVCacheWrapper uses backend "auto"
  // (outside SM100), which FlashInfer resolves per GPU.
  if (!geometry_.is_multimodal && geometry_.ragged_dtype)
    ragged_ = std::make_unique<FlashInferRaggedAttention>(kernels_, geometry_.device,
        geometry_.heads, geometry_.kv_heads, geometry_.head_dim, *geometry_.ragged_dtype);
}

void FlashInferAttnBackend::init_forward_metadata_out_graph(ForwardBatch& batch, bool replay) {
  PagedAttentionBackend::init_forward_metadata_out_graph(batch, replay);
  // Multimodal and deterministic EXTEND use paged KV; ordinary text EXTEND
  // reads the fresh K/V without cache quantization.
  use_ragged_ = !geometry_.is_multimodal && !deterministic_inference() &&
                batch.forward_mode == ForwardMode::EXTEND && !batch.spec_info;
  if (!use_ragged_) return;
  if (!ragged_)
    throw std::invalid_argument("FlashInfer text prefill requires a ragged prefill dtype");
  if (!prefix_) {
    prefix_ = std::make_unique<FlashInferPagedAttention>(kernels_, geometry_.module,
        geometry_.device, geometry_.heads, geometry_.kv_heads, geometry_.head_dim,
        geometry_.page_size, false);
    (void)kernels_.tvm_function("cascade", "merge_state");
  }
  const auto full = paged_attention_indptr(batch, geometry_.page_size);
  ragged_->plan(full.qo);
  std::vector<std::int32_t> ptr{0}, last;
  std::vector<std::int64_t> gather;
  const auto* full_ptr = full.kv.const_data_ptr<std::int32_t>();
  for (std::int64_t row = 0; row < batch.batch_size; ++row) {
    const auto length = batch.seq_lens_cpu[row] - batch.extend_seq_lens_cpu->at(row);
    const auto pages = (length + geometry_.page_size - 1) / geometry_.page_size;
    ptr.push_back(ptr.back() + pages);
    last.push_back(length ? (length - 1) % geometry_.page_size + 1 : 0);
    for (std::int64_t page = 0; page < pages; ++page) gather.push_back(full_ptr[row] + page);
  }
  extend_no_prefix_ = gather.empty();
  prefix_indices_ = at::Tensor{};
  if (!extend_no_prefix_) {
    const auto host_ptr = at::tensor(ptr, at::kInt), host_last = at::tensor(last, at::kInt);
    prefix_->plan(full.qo, host_ptr, host_last, full.tokens);
    prefix_indptr_ = host_ptr.to(geometry_.device);
    prefix_last_ = host_last.to(geometry_.device);
    prefix_gather_ = at::tensor(gather, at::kLong).to(geometry_.device);
  }
}

void FlashInferAttnBackend::run(const at::Tensor& q, const at::Tensor& k,
    const at::Tensor& v, const RadixAttention& layer, const PagedAttentionForwardArgs& args) const {
  const auto& b = *args.batch;
  if (!b.flashinfer) throw std::logic_error("FlashInfer attention plan is missing");
  auto out = args.output.narrow(0, 0, q.size(0));
  if (use_ragged_ && !b.decode && b.extend_mode == ForwardMode::EXTEND) {
    if (extend_no_prefix_) {
      ragged_->run(q, k, v, b.qo_indptr, out, layer.scaling);
    } else {
      // Each row's paged side contains only its cached prefix; merge its LSE
      // with the causal, unquantized fresh-token attention.
      if (!prefix_indices_.defined())
        prefix_indices_ = b.kv_indices.index_select(0, prefix_gather_);
      auto fresh = at::empty_like(out), cached = at::empty_like(out);
      auto s1 = at::empty({q.size(0), q.size(1)}, q.options().dtype(at::kFloat));
      auto s2 = at::empty_like(s1), merged_lse = at::empty_like(s1);
      ragged_->run(q, k, v, b.qo_indptr, fresh, layer.scaling, s1);
      prefix_->run(q, args.key_cache, args.value_cache, b.qo_indptr, prefix_indptr_,
          prefix_indices_, prefix_last_, cached, false, args.sm_scale, s2);
      if (args.v_scale_value != 1.0) cached.mul_(args.v_scale_value);
      const auto vec = std::max<std::int64_t>(16 / q.element_size(), q.size(2) / 32);
      if (q.size(1) <= 1024 / (q.size(2) / vec)) {
        tvm_ffi_call(kernels_.tvm_function("cascade", "merge_state"), q.device(),
            fresh, s1, cached, s2, out, merged_lse);
      } else {
        std::int64_t padded = 1;
        while (padded < q.size(2)) padded *= 2;
        TritonLaunchArgs launch;
        launch.pointer(out).pointer(merged_lse).pointer(fresh).pointer(s1)
            .pointer(cached).pointer(s2).constexpr_int(q.size(2)).constexpr_int(padded)
            .constexpr_bool(true);
        kernels_.launch_triton("sglang.kernels.ops.attention.merge_state.merge_state_kernel",
            launch, "{'debug': False, 'instrumentation_mode': ''}",
            {static_cast<std::uint32_t>(q.size(0)), static_cast<std::uint32_t>(q.size(1)), 1},
            reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream(q.get_device()).stream()));
      }
    }
    return;
  }
  // forward_extend: causal unless cross or ENCODER_ONLY attention; a layer
  // window reaches the kernel only through a window plan.
  const bool causal = !b.decode && !layer.is_cross_attention &&
      layer.attn_type != AttentionType::ENCODER_ONLY;
  const auto window_left = b.flashinfer->window_left() >= 0 ? layer.sliding_window_size : -1;
  b.flashinfer->run(q, args.key_cache, args.value_cache, b.qo_indptr, b.kv_indptr,
                   b.kv_indices, b.kv_last_page_len, out, causal, args.sm_scale, {},
                   window_left);
}
void TritonAttnBackend::run(const at::Tensor& q, const at::Tensor& k,
    const at::Tensor& v, const RadixAttention& layer, const PagedAttentionForwardArgs& args) const {
  const auto& b = *args.batch;
  if (!b.triton) throw std::logic_error("Triton attention plan is missing");
  auto out = args.output.narrow(0, 0, q.size(0));
  b.triton->run(q, k.contiguous(), v.contiguous(), args.key_cache, args.value_cache,
               b.qo_indptr, b.kv_indptr, b.kv_indices, out, layer.scaling,
               args.k_scale_value, args.v_scale_value);
}
}  // namespace qvac_grid
