#include "qvac_grid/mem_cache/paged_attention_kv_pool.h"
#include "qvac_grid/mem_cache/device_pool_info.h"
#include "qvac_grid/kernels/kv_cache_prefix.h"
#include "qvac_grid/layers/radix_attention.h"
#include "qvac_grid/mem_cache/kv/router.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/kernels/tvm_ffi_call.h"
#include <ATen/cuda/CUDAContext.h>
#include "qvac_grid/mem_cache/host_pool_transfer.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace qvac_grid {
namespace {

// The plain MHA pool protocol over the existing storage. The adapter owns no
// tensors; ordinary writes cast to the cache dtype and store FP8 as bytes.
class PagedMHAView final : public KVLayerView {
 public:
  explicit PagedMHAView(PagedAttentionKvPool& pool) : pool_(pool) {}
  void bind_kernels(const PackageKernels* kernels) {
    if (kernels) {
      if (kernels_ && kernels_ != kernels) throw std::logic_error("KV view kernel package cannot change");
      kernels_ = kernels;
    }
  }
  std::int64_t layer_num() const override { return pool_.layer_count(); }
  at::Tensor key(std::int64_t id, std::optional<double> scale) const override {
    if (scale) throw std::invalid_argument("MHA get_key_buffer does not take a scale");
    return pool_.key_cache(id);
  }
  at::Tensor value(std::int64_t id, std::optional<double> scale) const override {
    if (scale) throw std::invalid_argument("MHA get_value_buffer does not take a scale");
    return pool_.value_cache(id);
  }
  void store(const RadixAttention& attn, const KVWriteLoc& loc,
      at::Tensor k, at::Tensor v, const KVCacheScale& ks, const KVCacheScale& vs,
      std::optional<std::int64_t> override) override {
    const auto id = override.value_or(attn.layer_id);
    const auto dtype = pool_.key_cache(id).scalar_type();
    // The ordinary MHA write casts without the prefix path's saturation.
    if (k.scalar_type() != dtype) {
      const auto divide = [](at::Tensor x, const KVCacheScale& scale) {
        if (const auto* s = std::get_if<double>(&scale)) x.div_(*s);
        else if (const auto* t = std::get_if<at::Tensor>(&scale); t && t->defined()) x.div_(*t);
      };
      divide(k, ks); divide(v, vs); k = k.to(dtype); v = v.to(dtype);
    }
    auto cache_k = pool_.key_cache(id), cache_v = pool_.value_cache(id);
    const auto store_dtype = c10::isFloat8Type(dtype) ? at::kByte : dtype;
    k = k.view(store_dtype); v = v.view(store_dtype);
    cache_k = cache_k.view(store_dtype); cache_v = cache_v.view(store_dtype);
    if (!cache_k.is_cuda()) {
      cache_k.index_put_({loc.loc}, k); cache_v.index_put_({loc.loc}, v);
      return;
    }
    if (!kernels_) throw std::logic_error("CUDA KV view writes require the pool's kernel package");
    const auto width = cache_k.numel() / cache_k.size(0);
    const auto bytes = width * cache_k.element_size();
    // Symmetric-row policy of the JIT KV cache module. Geometry selects an
    // existing manifest entry; missing coverage fails, never compiles here.
    std::int64_t threads = 32;
    if (bytes % threads == 0) {
      auto per_thread = bytes / threads;
      while (per_thread % 8 == 0 && 2 * per_thread >= 64) {
        threads *= 2; per_thread /= 2;
      }
    }
    const bool pdl = at::cuda::getDeviceProperties(cache_k.get_device())->major >= 9;
    const auto operation = "kvcache_" + std::to_string(bytes) + "_" +
        std::to_string(bytes) + "_" + std::to_string(threads) + (pdl ? "_true" : "_false");
    tvm_ffi_call(kernels_->tvm_function(operation, "store_cache"), cache_k.device(),
        k.reshape({k.size(0), width}).view(at::kByte), v.reshape({v.size(0), width}).view(at::kByte),
        cache_k.reshape({cache_k.size(0), width}).view(at::kByte),
        cache_v.reshape({cache_v.size(0), width}).view(at::kByte), loc.loc,
        cache_k.size(0), std::int64_t{0});
  }
  void store_prefix(const PackageKernels& kernels, const RadixAttention& attn,
      at::Tensor loc, at::Tensor commit, at::Tensor k, at::Tensor v,
      const KVCacheScale& ks, const KVCacheScale& vs,
      std::optional<std::int64_t> override) override {
    pool_.set_kv_buffer_prefix_valid(kernels, attn, override.value_or(attn.layer_id),
        loc, commit, k, v, ks, vs);
  }
 private:
  PagedAttentionKvPool& pool_;
  const PackageKernels* kernels_ = nullptr;
};

std::int64_t require_positive(std::int64_t value, const char *name) {
  if (value <= 0) {
    throw std::invalid_argument(std::string(name) + " must be positive");
  }
  return value;
}

} // namespace

PagedAttentionKvPool::~PagedAttentionKvPool() = default;
PlainPoolRouter& PagedAttentionKvPool::layer_router(const PackageKernels* kernels) {
  if (!layer_router_) {
    routed_view_ = std::make_unique<PagedMHAView>(*this);
    layer_router_ = std::make_unique<PlainPoolRouter>(*routed_view_, "full");
  }
  static_cast<PagedMHAView&>(*routed_view_).bind_kernels(kernels);
  return *layer_router_;
}

MHATransferBufferInfo PagedAttentionKvPool::get_device_buffer_info() const {
  if (layers_.empty() || !storage_allocated())
    throw std::logic_error("HiCache requires allocated KV pool storage");
  MHATransferBufferInfo result;
  for (const auto& storage : layers_) {
    // QSA rows hold the full-attention K/V of the rank's KV heads; their
    // compressed keys are described separately by get_device_pool_infos.
    auto view = [](const at::Tensor& t) {
      return t.dim() == 2 ? t.unsqueeze(1) : t;
    };
    result.k_buffers.push_back(view(storage.key));
    result.v_buffers.push_back(view(storage.value));
  }
  result.target_layer_num = static_cast<int>(layers_.size());
  return result;
}

std::vector<DevicePoolInfo> PagedAttentionKvPool::get_device_pool_infos() const {
  if (layers_.empty() || !storage_allocated())
    throw std::logic_error("HiCache requires allocated KV pool storage");
  std::vector<DevicePoolInfo> result;
  const bool qsa = std::any_of(layers_.begin(), layers_.end(),
      [](const auto& layer) { return layer.kind == AttentionKvKind::Qsa; });
  if (!qsa) return result;
  // The indexer entry covers every full-attention layer of the pool.
  IndexKeyBufferInfo index;
  index.page_size = page_size_;
  index.key_layout = IndexKeyLayout::KEY_ROWS;
  index.compress_ratio = layers_.front().qsa_compress_ratio;
  std::vector<std::int64_t> ids;
  for (std::size_t i = 0; i < layers_.size(); ++i) {
    const auto& layer = layers_[i];
    if (layer.kind != AttentionKvKind::Qsa || layer.qsa_compress_ratio != index.compress_ratio ||
        !layer.qsa_compressed_key.defined())
      throw std::logic_error("HiCache QSA indexer requires every KV layer's compressed keys");
    // [compressed slots, index KV heads, head dim]; compressed slot = full slot // ratio.
    index.buffers.push_back(layer.qsa_compressed_key.view(
        {layer.qsa_compressed_key.size(0), 1, layer.qsa_index_dimension}));
    ids.push_back(static_cast<std::int64_t>(i));
  }
  result.push_back({"indexer", "kv", std::move(ids), std::move(index)});
  std::get<IndexKeyBufferInfo>(result.back().buffer_info).validate(result.back().layer_ids);
  return result;
}

std::vector<at::Tensor> PagedAttentionKvPool::kv_copy_buffers() const {
  if (!storage_allocated())
    throw std::logic_error("KV copy initialization requires allocated layer storage");
  std::vector<at::Tensor> buffers;
  for (const bool key : {true, false})
    for (std::size_t i = 0; i < layer_count(); ++i)
      buffers.push_back(key ? key_cache(i) : value_cache(i));
  return buffers;
}
void PagedAttentionKvPool::init_kv_copy_and_warmup(const PackageKernels& kernels) {
  if (layers_.empty()) return;
  if (!kv_copy_)
    kv_copy_ = std::make_unique<KvCacheCopy>(kv_copy_buffers(), kernels);
}
void PagedAttentionKvPool::init_kv_copy_and_warmup(KvCacheCopyKernel kernel) {
  if (layers_.empty()) return;
  if (!kv_copy_)
    kv_copy_ = std::make_unique<KvCacheCopy>(kv_copy_buffers(), std::move(kernel));
}
void PagedAttentionKvPool::move_kv_cache(const at::Tensor& target,
                                       const at::Tensor& source) const {
  if (layers_.empty()) return;
  if (!kv_copy_)
    throw std::logic_error("target KV copy plan was not initialized before serving");
  kv_copy_->move(target, source);
}

PagedAttentionKvPool::PagedAttentionKvPool(
    std::int64_t state_slots, std::int64_t max_context_length,
    std::int64_t page_size, std::int64_t page_count,
    std::int64_t head_dimension, at::Device device, at::ScalarType dtype,
    bool defer_storage, at::Tensor request_table)
    : state_slots_(require_positive(state_slots, "state slots")),
      max_context_length_(
          require_positive(max_context_length, "maximum context length")),
      row_capacity_(!request_table.defined() ? max_context_length_
                    : request_table.dim() == 2 ? request_table.size(1) : 0),
      page_size_(require_positive(page_size, "KV page size")),
      page_count_(require_positive(page_count, "KV page count")),
      max_pages_per_sequence_((row_capacity_ + page_size_ - 1) / page_size_),
      head_dimension_(require_positive(head_dimension, "KV head dimension")),
      device_(device), dtype_(dtype), defer_storage_(defer_storage),
      shared_request_table_(request_table.defined()),
      page_table_(
          at::zeros({state_slots_, max_pages_per_sequence_},
                    at::TensorOptions().device(device_).dtype(at::kInt))),
      state_to_token_(
          request_table.defined() ? request_table :
          at::zeros({state_slots_, max_context_length_},
                    at::TensorOptions().device(device_).dtype(at::kInt))) {
  if (shared_request_table_ && (row_capacity_ < max_context_length_ ||
      state_to_token_.size(0) != state_slots_ ||
      state_to_token_.device() != device_ || state_to_token_.scalar_type() != at::kInt))
    throw std::invalid_argument("shared request table has incompatible geometry or device");
  if (page_count_ >
      static_cast<std::int64_t>(std::numeric_limits<std::int32_t>::max())) {
    throw std::invalid_argument("KV page count exceeds int32 page-table range");
  }
  if (page_count_ * page_size_ >
      static_cast<std::int64_t>(std::numeric_limits<std::int32_t>::max())) {
    throw std::invalid_argument(
        "KV token capacity exceeds int32 location range");
  }
}

std::size_t
PagedAttentionKvPool::register_layer(AttentionKvKind kind,
                                     std::int64_t qsa_compress_ratio,
                                     std::int64_t qsa_index_dimension) {
  if (storage_frozen_ || kv_copy_) {
    throw std::logic_error(
        "KV layers must be registered before sequence allocation");
  }
  LayerStorage storage;
  storage.kind = kind;
  if (kind == AttentionKvKind::Qsa) {
    if (qsa_compress_ratio <= 0 || qsa_index_dimension <= 0 ||
        page_size_ % qsa_compress_ratio != 0) {
      throw std::invalid_argument(
          "QSA KV pages must align to the compression ratio");
    }
    storage.qsa_compress_ratio = qsa_compress_ratio;
    storage.qsa_index_dimension = qsa_index_dimension;
  }
  layers_.push_back(std::move(storage));
  if (!defer_storage_) allocate_storage();
  return layers_.size() - 1;
}

std::size_t PagedAttentionKvPool::register_mha_layer(std::int64_t kv_heads) {
  if (kv_heads <= 0)
    throw std::invalid_argument("KV head count must be positive");
  if (storage_frozen_ || kv_copy_) {
    throw std::logic_error(
        "KV layers must be registered before sequence allocation");
  }
  LayerStorage storage;
  storage.kind = AttentionKvKind::Mha;
  storage.mha_kv_heads = kv_heads;
  layers_.push_back(std::move(storage));
  if (!defer_storage_) allocate_storage();
  return layers_.size() - 1;
}

void PagedAttentionKvPool::allocate_storage() {
  if (storage_frozen_)
    throw std::logic_error("KV storage must be allocated before sequences");
  const auto options = at::TensorOptions().device(device_).dtype(dtype_);
  const std::int64_t padded_tokens = (page_count_ + 1) * page_size_;
  for (LayerStorage& storage : layers_) {
    if (storage.key.defined()) continue;
    if (storage.kind == AttentionKvKind::Mha && storage.mha_kv_heads > 0) {
      storage.key = at::zeros(
          {padded_tokens, storage.mha_kv_heads, head_dimension_}, options);
    } else {
      storage.key = at::zeros({padded_tokens, head_dimension_}, options);
    }
    storage.value = at::zeros_like(storage.key);
    if (storage.kind == AttentionKvKind::Qsa) {
      storage.qsa_compressed_key = at::zeros(
          {(padded_tokens + storage.qsa_compress_ratio - 1) /
               storage.qsa_compress_ratio,
           storage.qsa_index_dimension},
          options);
      // The QSA kernels read req_to_token with its own row width
      // (req_to_token.stride(0)): the request-to-token capacity, context
      // plus allocator headroom.
      if (!qsa_compact_token_table_.defined()) {
        qsa_compact_token_table_ = at::zeros(
            {state_slots_, row_capacity_},
            at::TensorOptions().device(device_).dtype(at::kInt));
      }
    }
  }
}

bool PagedAttentionKvPool::storage_allocated() const noexcept {
  return !layers_.empty() &&
         std::all_of(layers_.begin(), layers_.end(),
                     [](const LayerStorage& layer) { return layer.key.defined(); });
}

void PagedAttentionKvPool::store(std::size_t layer_index,
                                 const at::Tensor &token_locations,
                                 const at::Tensor &key,
                                 const at::Tensor &value) {
  LayerStorage &storage = layer(layer_index);
  if (token_locations.dim() != 1 ||
      (token_locations.scalar_type() != at::kInt &&
       token_locations.scalar_type() != at::kLong) ||
      token_locations.device() != device_ ||
      key.dim() != storage.key.dim() || value.dim() != storage.value.dim() ||
      key.size(0) != token_locations.size(0) ||
      value.size(0) != token_locations.size(0) ||
      key.sizes().slice(1) != storage.key.sizes().slice(1) ||
      value.sizes().slice(1) != storage.value.sizes().slice(1) ||
      key.device() != device_ || value.device() != device_ ||
      key.scalar_type() != dtype_ || value.scalar_type() != dtype_) {
    throw std::invalid_argument("invalid paged KV store inputs");
  }
  const at::Tensor locations = token_locations.to(at::kLong);
  storage.key.index_copy_(0, locations, key);
  storage.value.index_copy_(0, locations, value);
}

void PagedAttentionKvPool::store_prefix(const PackageKernels& kernels,
    std::size_t layer_index, at::Tensor loc, at::Tensor commit,
    const at::Tensor& key, const at::Tensor& value) {
  auto& storage = layer(layer_index);
  if (loc.dim() != 2) throw std::invalid_argument("loc_2d must be rank-2");
  if (commit.dim() != 1 || commit.size(0) != loc.size(0))
    throw std::invalid_argument("commit_lens must match loc_2d batch size");
  if (key.dim() == 0 || value.dim() == 0 || key.size(0) != loc.numel() || value.size(0) != loc.numel())
    throw std::invalid_argument("KV rows must match loc_2d size");
  if (key.sizes().slice(1) != storage.key.sizes().slice(1) ||
      value.sizes().slice(1) != storage.value.sizes().slice(1) ||
      key.device() != device_ || value.device() != device_ ||
      key.scalar_type() != dtype_ || value.scalar_type() != dtype_)
    throw std::invalid_argument("invalid paged KV prefix store inputs (expected storage dtype/layout)");
  loc = loc.to(device_, at::kLong, true);
  commit = commit.to(device_, at::kInt, true);
  if (!device_.is_cuda()) {
    // Non-CUDA branch; there is no GPU masked packing fallback.
    auto rows = at::arange(loc.size(1), loc.options());
    auto valid = at::nonzero((rows.unsqueeze(0) < commit.to(at::kLong).unsqueeze(1)).reshape({-1})).flatten();
    if (valid.numel()) store(layer_index, loc.reshape({-1}).index_select(0, valid),
        key.index_select(0, valid), value.index_select(0, valid));
    return;
  }
  const auto row_dim = storage.key.numel() / storage.key.size(0);
  if (storage.value.numel() / storage.value.size(0) != row_dim)
    throw std::invalid_argument("prefix-valid commit requires equal-width K/V rows");
  qvac_grid::set_kv_buffer_prefix_valid(kernels, key, value, storage.key, storage.value, loc, commit, row_dim);
}

void PagedAttentionKvPool::set_kv_buffer_prefix_valid(const PackageKernels& kernels,
    const RadixAttention& attn, std::size_t layer_index, at::Tensor loc,
    at::Tensor commit, at::Tensor key, at::Tensor value,
    const KVCacheScale& k_scale, const KVCacheScale& v_scale) {
  auto& storage = layer(layer_index);
  if (loc.dim() != 2) throw std::invalid_argument("loc_2d must be rank-2");
  if (commit.dim() != 1 || commit.size(0) != loc.size(0))
    throw std::invalid_argument("commit_lens must match loc_2d batch size");
  if (key.dim() == 0 || value.dim() == 0 || key.size(0) != loc.numel() || value.size(0) != loc.numel())
    throw std::invalid_argument("KV rows must match loc_2d size");
  if (key.sizes().slice(1) != storage.key.sizes().slice(1) ||
      value.sizes().slice(1) != storage.value.sizes().slice(1) ||
      key.device() != device_ || value.device() != device_)
    throw std::invalid_argument("invalid paged KV prefix layout/device");
  loc = loc.to(device_, at::kLong, true);
  commit = commit.to(device_, at::kInt, true);
  const auto divide = [](at::Tensor x, const KVCacheScale& scale) {
    if (const auto* scalar = std::get_if<double>(&scale)) x.div_(*scalar);
    else if (const auto* tensor = std::get_if<at::Tensor>(&scale); tensor && tensor->defined())
      x.div_(*tensor);
  };
  const auto convert = [&](at::Tensor& k, at::Tensor& v, bool saturate) {
    if (k.scalar_type() == dtype_) return;
    divide(k, k_scale); divide(v, v_scale);
    if (saturate && dtype_ == at::kFloat8_e4m3fn) {
      k = k.clamp(-448., 448.); v = v.clamp(-448., 448.);
    }
    k = k.to(dtype_); v = v.to(dtype_);
  };
  if (!device_.is_cuda()) {
    auto rows = at::arange(loc.size(1), loc.options());
    auto valid = at::nonzero((rows.unsqueeze(0) < commit.to(at::kLong).unsqueeze(1)).reshape({-1})).flatten();
    if (!valid.numel()) return;
    key = key.index_select(0, valid); value = value.index_select(0, valid);
    // The CPU prefix path delegates to ordinary set_kv_buffer, whose cast does
    // not apply the CUDA prefix path's saturation clamp.
    convert(key, value, false);
    store(layer_index, loc.reshape({-1}).index_select(0, valid), key, value);
    return;
  }
  const auto row_dim = storage.key.numel() / storage.key.size(0);
  if (storage.value.numel() / storage.value.size(0) != row_dim)
    throw std::invalid_argument("prefix-valid commit requires equal-width K/V rows");
  const auto ks = resolve_fused_kv_scale(k_scale, attn.k_scale, attn.k_scale_float);
  const auto vs = resolve_fused_kv_scale(v_scale, attn.v_scale, attn.v_scale_float);
  const auto is_device_tensor = [](const KVCacheScale& scale) {
    const auto* tensor = std::get_if<at::Tensor>(&scale);
    return tensor && tensor->defined() && tensor->is_cuda();
  };
  if (key.scalar_type() != dtype_ && dtype_ == at::kFloat8_e4m3fn && ks && vs) {
    set_kv_buffer_prefix_valid_fp8(kernels, key, value, storage.key, storage.value,
        *ks, *vs, loc, commit, row_dim, is_device_tensor(k_scale), is_device_tensor(v_scale));
    return;
  }
  convert(key, value, true);
  store_prefix(kernels, layer_index, loc, commit, key, value);
}

at::Tensor
PagedAttentionKvPool::gather_key(std::size_t layer_index,
                                 const at::Tensor &token_locations) const {
  layer_transfer_.wait(layer_index);
  const LayerStorage &storage = layer(layer_index);
  return storage.key.index_select(0, token_locations.to(at::kLong));
}

at::Tensor
PagedAttentionKvPool::gather_value(std::size_t layer_index,
                                   const at::Tensor &token_locations) const {
  layer_transfer_.wait(layer_index);
  const LayerStorage &storage = layer(layer_index);
  return storage.value.index_select(0, token_locations.to(at::kLong));
}

at::Tensor PagedAttentionKvPool::locations_for_positions(
    std::int64_t state_slot, const at::Tensor &logical_positions) const {
  validate_state_slot(state_slot);
  if (logical_positions.dim() != 1 ||
      (logical_positions.scalar_type() != at::kInt &&
       logical_positions.scalar_type() != at::kLong) ||
      logical_positions.device() != device_) {
    throw std::invalid_argument("invalid paged KV logical positions");
  }
  return state_to_token_.select(0, state_slot)
      .index_select(0, logical_positions.to(at::kLong))
      .to(at::kLong);
}

at::Tensor PagedAttentionKvPool::locations_for_positions(
    const at::Tensor &state_indices,
    const at::Tensor &logical_positions) const {
  if (state_indices.dim() != 1 ||
      (state_indices.scalar_type() != at::kInt &&
       state_indices.scalar_type() != at::kLong) ||
      state_indices.device() != device_ ||
      (logical_positions.dim() != 1 && logical_positions.dim() != 2) ||
      logical_positions.size(0) != state_indices.size(0) ||
      (logical_positions.scalar_type() != at::kInt &&
       logical_positions.scalar_type() != at::kLong) ||
      logical_positions.device() != device_) {
    throw std::invalid_argument("invalid paged KV tensor-indexed positions");
  }
  if (logical_positions.dim() == 2 && logical_positions.size(1) == 0) {
    // Preserve index_select's state validation even with no positions.
    return state_to_token_.index_select(0, state_indices.to(at::kLong))
        .gather(1, logical_positions.to(at::kLong)).to(at::kLong);
  }
  // Select pairs directly, without copying a context-width row per token.
  // Advanced indexing normally wraps negative indices. Map them out of bounds
  // instead to retain index_select/gather's rejection, without a host sync.
  at::Tensor states = state_indices.to(at::kLong);
  at::Tensor positions = logical_positions.to(at::kLong);
  states = at::where(states.ge(0), states, state_to_token_.size(0));
  positions = at::where(positions.ge(0), positions, state_to_token_.size(1));
  if (positions.dim() == 2) states = states.unsqueeze(1);
  return state_to_token_.index({states, positions}).to(at::kLong);
}

at::Tensor PagedAttentionKvPool::page_table_for_states(
    const at::Tensor &state_indices) const {
  if (state_indices.dim() != 1 ||
      (state_indices.scalar_type() != at::kInt &&
       state_indices.scalar_type() != at::kLong) ||
      state_indices.device() != device_) {
    throw std::invalid_argument("invalid paged KV tensor-indexed states");
  }
  return page_table_.index_select(0, state_indices.to(at::kLong));
}

std::size_t PagedAttentionKvPool::memory_usage_bytes() const {
  std::size_t bytes = 0;
  for (const auto& layer : layers_)
    for (const auto* tensor : {&layer.key, &layer.value, &layer.qsa_compressed_key})
      if (tensor->defined()) bytes += tensor->nbytes();
  return bytes;
}

const at::Tensor &
PagedAttentionKvPool::key_cache(std::size_t layer_index) const {
  layer_transfer_.wait(layer_index);
  return raw_key_cache(layer_index);
}

const at::Tensor&
PagedAttentionKvPool::raw_key_cache(std::size_t layer_index) const {
  const at::Tensor& key = layer(layer_index).key;
  if (!key.defined())
    throw std::logic_error("paged KV storage has not been allocated");
  return key;
}

const at::Tensor &
PagedAttentionKvPool::value_cache(std::size_t layer_index) const {
  layer_transfer_.wait(layer_index);
  return raw_value_cache(layer_index);
}

const at::Tensor&
PagedAttentionKvPool::raw_value_cache(std::size_t layer_index) const {
  const at::Tensor& value = layer(layer_index).value;
  if (!value.defined())
    throw std::logic_error("paged KV storage has not been allocated");
  return value;
}

const at::Tensor &
PagedAttentionKvPool::qsa_compressed_key_cache(std::size_t layer_index) const {
  layer_transfer_.wait(layer_index);
  const LayerStorage &storage = layer(layer_index);
  if (!storage.qsa_compressed_key.defined()) {
    throw std::logic_error("paged KV layer has no QSA index storage");
  }
  return storage.qsa_compressed_key;
}

const at::Tensor &PagedAttentionKvPool::qsa_compact_token_table() const {
  if (!qsa_compact_token_table_.defined()) {
    throw std::logic_error("paged KV pool has no QSA compact token table");
  }
  return qsa_compact_token_table_;
}

void PagedAttentionKvPool::validate_state_slot(std::int64_t state_slot) const {
  if (state_slot < 0 || state_slot >= state_slots_) {
    throw std::out_of_range("paged KV state slot is out of range");
  }
}

void PagedAttentionKvPool::copy_page(std::int32_t source_page, std::int32_t replacement) {
    for (LayerStorage &storage : layers_) {
      storage.key.narrow(0, replacement * page_size_, page_size_)
          .copy_(storage.key.narrow(0, source_page * page_size_, page_size_));
      storage.value.narrow(0, replacement * page_size_, page_size_)
          .copy_(storage.value.narrow(
              0, source_page * page_size_, page_size_));
      if (storage.qsa_compressed_key.defined()) {
        const std::int64_t compressed_page_size =
            page_size_ / storage.qsa_compress_ratio;
        storage.qsa_compressed_key
            .narrow(0, replacement * compressed_page_size,
                    compressed_page_size)
            .copy_(storage.qsa_compressed_key.narrow(
                0, source_page * compressed_page_size, compressed_page_size));
      }
    }
}

void PagedAttentionKvPool::clear_storage() {
  for (LayerStorage &storage : layers_) {
    if (storage.key.defined()) storage.key.zero_();
    if (storage.value.defined()) storage.value.zero_();
    if (storage.qsa_compressed_key.defined()) {
      storage.qsa_compressed_key.zero_();
    }
  }
  storage_frozen_ = false;
}

void PagedAttentionKvPool::clear_page(std::int32_t page_id) {
  for (LayerStorage &storage : layers_) {
    storage.key.narrow(0, page_id * page_size_, page_size_).zero_();
    storage.value.narrow(0, page_id * page_size_, page_size_).zero_();
    if (storage.qsa_compressed_key.defined()) {
      const std::int64_t compressed_page_size =
          page_size_ / storage.qsa_compress_ratio;
      storage.qsa_compressed_key
          .narrow(0, page_id * compressed_page_size, compressed_page_size)
          .zero_();
    }
  }
}

const PagedAttentionKvPool::LayerStorage &
PagedAttentionKvPool::layer(std::size_t index) const {
  if (index >= layers_.size()) {
    throw std::out_of_range("paged KV layer index is out of range");
  }
  return layers_[index];
}

PagedAttentionKvPool::LayerStorage &
PagedAttentionKvPool::layer(std::size_t index) {
  return const_cast<LayerStorage &>(
      static_cast<const PagedAttentionKvPool *>(this)->layer(index));
}

} // namespace qvac_grid
