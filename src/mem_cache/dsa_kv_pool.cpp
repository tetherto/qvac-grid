#include "qvac_grid/mem_cache/dsa_kv_pool.h"

#include <algorithm>
#include <limits>
#include <set>
#include <stdexcept>

namespace qvac_grid {
namespace {
void check_product(std::initializer_list<std::int64_t> dimensions) {
  __int128 size = 1;
  for (const auto dim : dimensions) {
    if (dim < 0) throw std::invalid_argument("negative DSA storage dimension");
    size *= dim;
    if (size > std::numeric_limits<std::int64_t>::max())
      throw std::overflow_error("DSA storage size exceeds int64");
  }
}
}

void DsaKvPoolDescriptor::validate() const {
  if (size <= 0 || page_size <= 0 || size % page_size ||
      size > std::numeric_limits<std::int64_t>::max() - page_size - 1 ||
      kv_lora_rank <= 0 || qk_rope_head_dim < 0 || index_kpool <= 0 ||
      page_size % index_kpool || layer_ids.empty() || max_running_requests < 0 ||
      tail_extra_slots < 0)
    throw std::invalid_argument("incomplete DSA KV pool descriptor or unaligned token capacity");
  // The TRT-LLM layout stores raw rows (kv_lora_rank + qk_rope_head_dim) in
  // the pool dtype, NoPE or RoPE. The scaled FP8 layout (FP32 block scales +
  // BF16 RoPE tail) belongs to the FlashMLA backends, which this pool does not
  // serve.
  if (dtype != at::kBFloat16 && dtype != at::kFloat8_e4m3fn)
    throw std::invalid_argument("DSA KV pool requires BF16 or raw FP8 latent KV; the scaled FP8 (FlashMLA) layout is not implemented");
  // These constraints belong to the CUDA indexer kernels, not this checkpoint.
  if (index_head_dim != 128 || page_size / index_kpool != 64)
    throw std::invalid_argument("the CUDA DSA index cache requires head_dim 128 and 64-token physical pages");
  if (index_kpool > 1 && (!index_kpool_compress || 64 % index_kpool))
    throw std::invalid_argument("pooled DSA requires compression and an index_kpool dividing 64");
  if (index_kpool_compress && (index_kpool <= 1 || max_running_requests <= 0))
    throw std::invalid_argument("compressed DSA tails require pooled keys and request capacity");
  if (max_running_requests == std::numeric_limits<std::int64_t>::max() ||
      tail_extra_slots > std::numeric_limits<std::int64_t>::max() - index_kpool ||
      qk_rope_head_dim > std::numeric_limits<std::int64_t>::max() - kv_lora_rank)
    throw std::overflow_error("DSA storage dimensions exceed int64");
  if (!skip_topk_layers.empty() && skip_topk_layers.size() != layer_ids.size())
    throw std::invalid_argument("DSA skip-topk mask must match full-attention layer slots");
  std::set<std::int64_t> ids;
  for (auto id : layer_ids)
    if (id < 0 || !ids.insert(id).second)
      throw std::invalid_argument("DSA global layer ids must be distinct and nonnegative");
  check_product({size + page_size, kv_lora_rank + qk_rope_head_dim, 2});
  check_product({(size + page_size + 1) / page_size,
                 page_size / index_kpool, index_head_dim + 4});
  check_product({max_running_requests + 1, index_kpool + tail_extra_slots,
                 index_head_dim, 2});
}
std::int64_t DsaKvPoolDescriptor::index_page_size() const { return page_size / index_kpool; }
std::int64_t DsaKvPoolDescriptor::num_pages() const { return (size + page_size + 1) / page_size; }
std::int64_t DsaKvPoolDescriptor::kv_cache_dim() const { return kv_lora_rank + qk_rope_head_dim; }
std::int64_t DsaKvPoolDescriptor::index_page_bytes() const {
  return index_page_size() * (index_head_dim + index_head_dim / 128 * 4);
}
std::int64_t DsaKvPoolDescriptor::tail_width() const { return index_kpool + tail_extra_slots; }

DSATokenToKVPool::DSATokenToKVPool(DsaKvPoolDescriptor descriptor, at::Device device)
    : descriptor_(std::move(descriptor)), device_(device) {
  descriptor_.validate();
  if (descriptor_.skip_topk_layers.empty())
    descriptor_.skip_topk_layers.assign(descriptor_.layer_ids.size(), false);
  const auto& d = descriptor_;
  const auto options = at::TensorOptions().device(device);
  for (std::size_t i = 0; i < d.layer_ids.size(); ++i) {
    kv_.push_back(at::zeros({d.size + d.page_size, 1, d.kv_cache_dim()}, options.dtype(d.dtype)));
    index_.push_back(at::zeros({d.skip_topk_layers[i] ? 0 : d.num_pages(),
                               d.index_page_bytes()}, options.dtype(at::kByte)));
    if (d.index_kpool_compress) {
      const auto rows = d.skip_topk_layers[i] ? 0 : d.max_running_requests + 1;
      tail_k_.push_back(at::zeros({rows, d.tail_width(), d.index_head_dim}, options.dtype(at::kBFloat16)));
      tail_score_.push_back(at::zeros_like(tail_k_.back()));
    }
  }
}
std::size_t DSATokenToKVPool::layer_slot(std::int64_t id) const {
  const auto& ids = descriptor_.layer_ids;
  const auto it = std::find(ids.begin(), ids.end(), id);
  if (it == ids.end()) throw std::out_of_range("DSA pool has no global layer " + std::to_string(id));
  return static_cast<std::size_t>(it - ids.begin());
}
std::vector<DevicePoolInfo> DSATokenToKVPool::get_device_pool_infos() const {
  const auto& d = descriptor_;
  MLABufferInfo mla;
  mla.buffers = kv_;
  mla.device_layer_num = static_cast<std::int64_t>(kv_.size());
  for (std::int64_t i = 0; i < mla.device_layer_num; ++i) mla.layer_indices.push_back(i);
  mla.page_size = d.page_size;
  mla.kv_lora_rank = d.kv_lora_rank;
  mla.qk_rope_head_dim = d.qk_rope_head_dim;
  mla.kv_cache_dim = d.kv_cache_dim();
  mla.dtype = d.dtype;
  mla.device = device_;
  // Raw FP8 NoPE is a typed row, not packed FP8+RoPE storage. This pool
  // owns no device pointer table; the transfer binding builds its own.
  mla.validate(d.layer_ids);
  std::vector<DevicePoolInfo> result;
  result.push_back({"kv", "kv", d.layer_ids, std::move(mla)});
  IndexKeyBufferInfo index;
  index.page_size = d.page_size;
  index.compress_ratio = d.index_kpool;
  index.kernel_page_size = d.index_page_size();
  std::vector<std::int64_t> ids;
  for (std::size_t i = 0; i < index_.size(); ++i) {
    if (d.skip_topk_layers[i]) continue;
    index.buffers.push_back(index_[i]);
    ids.push_back(d.layer_ids[i]);
  }
  if (!ids.empty()) {
    index.validate(ids);
    result.push_back({"indexer", "kv", std::move(ids), std::move(index)});
  }
  for (const auto& info : result) info.validate();
  return result;
}
const at::Tensor& DSATokenToKVPool::get_key_buffer(std::int64_t id) const {
  const auto slot = layer_slot(id);
  layer_transfer_.wait(slot);
  return kv_.at(slot);
}
const at::Tensor& DSATokenToKVPool::get_index_k_with_scale_buffer(std::int64_t id) const {
  const auto slot = layer_slot(id);
  layer_transfer_.wait(slot);
  return index_.at(slot);
}
const at::Tensor& DSATokenToKVPool::raw_key_buffer(std::int64_t id) const { return kv_.at(layer_slot(id)); }
const at::Tensor& DSATokenToKVPool::raw_index_k_with_scale_buffer(std::int64_t id) const { return index_.at(layer_slot(id)); }
const at::Tensor& DSATokenToKVPool::compress_tail_k(std::int64_t id) const {
  if (!descriptor_.index_kpool_compress) throw std::logic_error("DSA compression tails are disabled");
  return tail_k_.at(layer_slot(id));
}
const at::Tensor& DSATokenToKVPool::compress_tail_score(std::int64_t id) const {
  if (!descriptor_.index_kpool_compress) throw std::logic_error("DSA compression tails are disabled");
  return tail_score_.at(layer_slot(id));
}
at::Tensor DSATokenToKVPool::index_key_view(std::int64_t id) const {
  const auto& b = get_index_k_with_scale_buffer(id);
  const auto& d = descriptor_;
  return b.narrow(1, 0, d.index_page_size() * d.index_head_dim)
      .view({b.size(0), d.index_page_size(), d.index_head_dim}).view(at::kFloat8_e4m3fn);
}
at::Tensor DSATokenToKVPool::index_scale_view(std::int64_t id) const {
  const auto& b = get_index_k_with_scale_buffer(id);
  const auto& d = descriptor_;
  return b.narrow(1, d.index_page_size() * d.index_head_dim,
                  d.index_page_size() * (d.index_head_dim / 128 * 4))
      .view(at::kFloat).view({b.size(0), d.index_page_size(), d.index_head_dim / 128});
}
void DSATokenToKVPool::set_compress_tail_for_request(std::int64_t id,
    const at::Tensor& req, const at::Tensor& key, const at::Tensor& score,
    std::int64_t n, std::int64_t start) {
  auto tail_k = compress_tail_k(id), tail_score = compress_tail_score(id);
  if (!tail_k.size(0) || n < 0 || n >= descriptor_.index_kpool || start < 0 ||
      req.numel() != 1 || req.device() != device_ ||
      (req.scalar_type() != at::kInt && req.scalar_type() != at::kLong))
    throw std::invalid_argument("invalid DSA request tail write");
  if (!n) return;  // the ring stays untouched at a pool boundary
  if (key.device() != device_ || score.device() != device_ ||
      key.scalar_type() != at::kBFloat16 || score.scalar_type() != at::kBFloat16 ||
      key.sizes() != at::IntArrayRef({n, descriptor_.index_head_dim}) || score.sizes() != key.sizes())
    throw std::invalid_argument("DSA tail keys and scores must be BF16 [remaining, index_head_dim]");
  auto slots = at::remainder(at::arange(n, req.options().dtype(at::kLong)) + start,
                             descriptor_.tail_width());
  tail_k.index_put_({req.to(at::kLong), slots}, key);
  tail_score.index_put_({req.to(at::kLong), slots}, score);
}
std::size_t DSATokenToKVPool::memory_usage_bytes() const {
  std::size_t total = 0;
  for (const auto* buffers : {&kv_, &index_, &tail_k_, &tail_score_})
    for (const auto& tensor : *buffers) total += tensor.nbytes();
  return total;
}
at::Tensor DSATokenToKVPool::page_indices(std::span<const std::int64_t> ids) const {
  std::set<std::int64_t> seen;
  for (auto id : ids)
    if (id <= 0 || id >= descriptor_.num_pages() || !seen.insert(id).second)
      throw std::invalid_argument("DSA snapshot requires distinct allocated non-padding pages");
  return at::tensor(std::vector<std::int64_t>(ids.begin(), ids.end()), at::kLong).to(device_);
}
void DSATokenToKVPool::validate_request_row(std::int64_t row) const {
  if (row <= 0 || row > descriptor_.max_running_requests)
    throw std::invalid_argument("DSA tail request row exceeds pool capacity or is padding");
}
DsaPoolSnapshot DSATokenToKVPool::get_cpu_copy(std::span<const std::int64_t> ids,
    std::optional<std::int64_t> row) const {
  const auto pages = page_indices(ids);
  if (row) validate_request_row(*row);
  DsaPoolSnapshot result;
  for (std::size_t i = 0; i < kv_.size(); ++i) {
    result.kv.push_back(kv_[i].view({descriptor_.num_pages(), descriptor_.page_size,
                                   1, descriptor_.kv_cache_dim()}).view(at::kByte)
        .index_select(0, pages).view(descriptor_.dtype).cpu());
    result.index_k.push_back(index_[i].size(0) ? index_[i].index_select(0, pages).cpu()
                                             : index_[i].cpu());
    if (descriptor_.index_kpool_compress && row) {
      result.tail_k.push_back(tail_k_[i].size(0) ? tail_k_[i][*row].cpu().clone() : at::Tensor());
      result.tail_score.push_back(tail_score_[i].size(0) ? tail_score_[i][*row].cpu().clone() : at::Tensor());
    }
  }
  return result;
}
void DSATokenToKVPool::load_cpu_copy(const DsaPoolSnapshot& snapshot,
    std::span<const std::int64_t> ids, std::optional<std::int64_t> row) {
  const auto pages = page_indices(ids);
  if (row) validate_request_row(*row);
  const bool tails = descriptor_.index_kpool_compress && row.has_value();
  if (snapshot.kv.size() != kv_.size() || snapshot.index_k.size() != index_.size() ||
      snapshot.tail_k.size() != (tails ? tail_k_.size() : 0) ||
      snapshot.tail_score.size() != (tails ? tail_score_.size() : 0))
    throw std::invalid_argument("DSA snapshot layer/tail count differs from pool");
  // Validate every tensor before writing any destination storage.
  const auto require_shape = [](const at::Tensor& tensor, at::IntArrayRef shape, at::ScalarType dtype) {
    if (!tensor.defined() || !tensor.device().is_cpu() || tensor.sizes() != shape || tensor.scalar_type() != dtype)
      throw std::invalid_argument("DSA snapshot shape, device or dtype differs from pool");
  };
  for (std::size_t i = 0; i < kv_.size(); ++i) {
    require_shape(snapshot.kv[i], {static_cast<std::int64_t>(ids.size()), descriptor_.page_size, 1,
                                  descriptor_.kv_cache_dim()}, descriptor_.dtype);
    require_shape(snapshot.index_k[i], {index_[i].size(0) ? static_cast<std::int64_t>(ids.size()) : 0,
                                       descriptor_.index_page_bytes()}, at::kByte);
    if (tails && tail_k_[i].size(0)) {
      require_shape(snapshot.tail_k[i], {descriptor_.tail_width(), descriptor_.index_head_dim}, at::kBFloat16);
      require_shape(snapshot.tail_score[i], snapshot.tail_k[i].sizes(), at::kBFloat16);
    } else if (tails && (snapshot.tail_k[i].defined() || snapshot.tail_score[i].defined())) {
      throw std::invalid_argument("DSA snapshot contains tails for a skipped index layer");
    }
  }
  for (std::size_t i = 0; i < kv_.size(); ++i) {
    // Byte views preserve FP8 storage and work on CPU retraction tests too.
    kv_[i].view({descriptor_.num_pages(), descriptor_.page_size, 1, descriptor_.kv_cache_dim()})
        .view(at::kByte).index_copy_(0, pages, snapshot.kv[i].to(device_).view(at::kByte));
    if (index_[i].size(0)) index_[i].index_copy_(0, pages, snapshot.index_k[i].to(device_));
    if (tails && tail_k_[i].size(0)) {
      tail_k_[i][*row].copy_(snapshot.tail_k[i].to(device_));
      tail_score_[i][*row].copy_(snapshot.tail_score[i].to(device_));
    }
  }
}
void DSATokenToKVPool::move_kv_cache(const at::Tensor& target, const at::Tensor& source) {
  if (target.numel() == 0 && source.numel() == 0) return;
  if (descriptor_.index_kpool != 1)
    throw std::invalid_argument("moving pooled DSA index keys requires regrouping tokens");
  if (target.dim() != 1 || source.sizes() != target.sizes() ||
      target.device() != device_ || source.device() != device_ ||
      (target.scalar_type() != at::kInt && target.scalar_type() != at::kLong) ||
      (source.scalar_type() != at::kInt && source.scalar_type() != at::kLong))
    throw std::invalid_argument("DSA move requires equal integer token-location vectors on the pool device");
  auto dst = target.to(at::kLong), src = source.to(at::kLong);
  auto dst_page = at::floor_divide(dst, descriptor_.index_page_size());
  auto src_page = at::floor_divide(src, descriptor_.index_page_size());
  auto dst_off = at::remainder(dst, descriptor_.index_page_size());
  auto src_off = at::remainder(src, descriptor_.index_page_size());
  for (std::size_t i = 0; i < kv_.size(); ++i) {
    auto bytes = kv_[i].view(at::kByte);
    bytes.index_copy_(0, dst, bytes.index_select(0, src));
    if (!index_[i].size(0)) continue;
    // Indexing uint8 avoids relying on FP8 indexing support on CPU.
    auto keys = index_key_view(descriptor_.layer_ids[i]).view(at::kByte);
    auto scales = index_scale_view(descriptor_.layer_ids[i]);
    keys.index_put_({dst_page, dst_off}, keys.index({src_page, src_off}));
    scales.index_put_({dst_page, dst_off}, scales.index({src_page, src_off}));
  }
}
}  // namespace qvac_grid
