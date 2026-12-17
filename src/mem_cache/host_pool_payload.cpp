// Host pool payload layouts (MHA, Mamba, MLA, DSA).
#include "qvac_grid/mem_cache/host_pool_payload.h"
#include <limits>
#include <stdexcept>

namespace qvac_grid {
namespace {
std::int64_t product(at::IntArrayRef dims) {
  std::int64_t result = 1;
  for (auto d : dims) {
    if (d < 0 || (d && result > std::numeric_limits<std::int64_t>::max() / d))
      throw std::invalid_argument("Host payload shape overflows int64");
    result *= d;
  }
  return result;
}
std::int64_t bytes(const at::Tensor& t) {
  return product({t.numel(), static_cast<std::int64_t>(t.element_size())});
}
at::Tensor allocate_tensor(const HostTensorAllocator& allocate, at::IntArrayRef dims,
                           at::ScalarType dtype, std::optional<std::int64_t> granularity) {
  product({product(dims), static_cast<std::int64_t>(c10::elementSize(dtype))});
  auto tensor = product(dims) == 0 ? at::empty(dims, at::TensorOptions().dtype(dtype))
                                 : allocate(dims, dtype, granularity);
  if (!tensor.defined() || !tensor.device().is_cpu() || tensor.scalar_type() != dtype ||
      tensor.sizes() != dims || !tensor.is_contiguous())
    throw std::invalid_argument("Host allocator returned incompatible payload storage");
  return tensor;
}
void check_index(std::int64_t index, std::int64_t size, std::int64_t count = 1) {
  if (index < 0 || count < 0 || index > size - count)
    throw std::out_of_range("Host payload index out of range");
}
at::Tensor flat_bytes(const at::Tensor& tensor) {
  return tensor.contiguous().view(at::kByte).reshape({-1});
}
void add_meta(HostPageBufferMeta& meta, const at::Tensor& buffer,
              std::int64_t offset, std::int64_t length) {
  meta.pointers.push_back(reinterpret_cast<std::uintptr_t>(buffer.data_ptr()) + offset);
  meta.lengths.push_back(length);
}
}  // namespace

void HostPayloadPool::cache_flat_page() const {
  std::call_once(flat_page_once_, [this] {
    const auto page = get_dummy_flat_data_page();
    flat_page_numel_ = page.numel();
    flat_page_dtype_ = page.scalar_type();
  });
}
std::int64_t HostPayloadPool::flat_data_page_bytes() const {
  cache_flat_page();
  return product({flat_page_numel_, static_cast<std::int64_t>(c10::elementSize(flat_page_dtype_))});
}
// get_data_page(index, flat=True) as bytes: one strided copy into the caller's page.
void HostPayloadPool::get_data_page(std::int64_t index, std::span<std::byte> out) const {
  const auto page = get_data_page(index, false);
  if (static_cast<std::int64_t>(out.size()) != bytes(page))
    throw std::invalid_argument("Host page byte size mismatch");
  if (out.empty()) return;
  at::from_blob(out.data(), page.sizes(), at::TensorOptions().dtype(page.scalar_type()))
      .copy_(page);
}
HostKVCache::DummyFlatDataPage HostPayloadPool::get_dummy_flat_data_page_bytes() const {
  auto page = std::make_shared<at::Tensor>(get_dummy_flat_data_page().contiguous());
  const auto size = static_cast<std::size_t>(page->nbytes());
  if (static_cast<std::int64_t>(size) != flat_data_page_bytes())
    throw std::logic_error("Host dummy page byte size mismatch");
  return {page, std::span<std::byte>(static_cast<std::byte*>(page->data_ptr()), size)};
}
void HostPayloadPool::set_from_flat_data_page(std::int64_t index,
                                              std::span<const std::byte> in) {
  if (static_cast<std::int64_t>(in.size()) != flat_data_page_bytes())
    throw std::invalid_argument("Host page byte size mismatch");
  // The view borrows the caller's bytes; the typed setter only reads it.
  set_from_flat_data_page(index, at::from_blob(const_cast<std::byte*>(in.data()), {flat_page_numel_},
                                               at::TensorOptions().dtype(flat_page_dtype_)));
}

void MambaStateBufferInfo::validate() const {
  if (!temporal.defined() || temporal.dim() < 2 || conv.empty())
    throw std::invalid_argument("Mamba temporal requires [layer, checkpoint, ...] and conv buffers");
  for (const auto& c : conv) {
    if (!c.defined() || c.dim() < 2 || c.size(0) != temporal.size(0) ||
        c.size(1) != temporal.size(1) || c.scalar_type() != conv.front().scalar_type())
      throw std::invalid_argument("Mamba conv layer/checkpoint axes or dtype mismatch");
  }
  for (const auto& s : extra_checkpoint_buffers)
    if (!s.defined() || s.dim() < 1 || s.size(0) != temporal.size(1))
      throw std::invalid_argument("Mamba side state checkpoint capacity mismatch");
  for (const auto& b : conv)
    if (b.device() != temporal.device())
      throw std::invalid_argument("Mamba state device mismatch");
  // Registered slot side state lives beside the checkpoint, or in host memory
  // when its owner keeps it there (copied by the same blocking slot copies).
  for (const auto& b : extra_checkpoint_buffers)
    if (b.device() != temporal.device() && !b.is_cpu())
      throw std::invalid_argument("Mamba side state device mismatch");
}

std::vector<std::int64_t> mamba_host_mapping_lengths(std::int64_t capacity,
    const MambaStateBufferInfo& info, const std::vector<MambaStateBufferInfo>& drafts) {
  if (capacity <= 0) throw std::invalid_argument("Mamba host capacity must be positive");
  info.validate();
  for (const auto& draft : drafts) {
    draft.validate();
    if (draft.temporal.size(0) != 1 || draft.conv.size() != info.conv.size())
      throw std::invalid_argument("Mamba packed draft requires one layer and matching convolution buffers");
    auto compare = [](const at::Tensor& a, const at::Tensor& b) {
      if (a.sizes().slice(1) != b.sizes().slice(1) ||
          a.scalar_type() != b.scalar_type() || a.device() != b.device())
        throw std::invalid_argument("Mamba packed draft shape, dtype or device mismatch");
    };
    compare(info.temporal, draft.temporal);
    for (std::size_t i = 0; i < info.conv.size(); ++i) compare(info.conv[i], draft.conv[i]);
  }
  const auto layers = info.temporal.size(0) + static_cast<std::int64_t>(drafts.size());
  std::vector<std::int64_t> result;
  auto append = [&](const at::Tensor& t, bool layered) {
    result.push_back(product({capacity, layered ? layers : 1,
        product(t.sizes().slice(layered ? 2 : 1)),
        static_cast<std::int64_t>(t.element_size())}));
  };
  append(info.temporal, true);
  for (const auto& c : info.conv) append(c, true);
  for (const auto& c : info.extra_checkpoint_buffers) append(c, false);
  for (const auto& d : drafts)
    for (const auto& c : d.extra_checkpoint_buffers) append(c, false);
  return result;
}

MambaPoolHost::MambaPoolHost(std::int64_t size, MambaStateBufferInfo info,
    std::string layout, HostTensorAllocator allocate, std::vector<MambaStateBufferInfo> drafts)
    : HostPayloadPool(size, 1), layout_(std::move(layout)) {
  if (layout_ != "page_first" && layout_ != "page_first_direct")
    throw std::invalid_argument("Unsupported Mamba host layout: " + layout_);
  for (auto row : mamba_host_mapping_lengths(1, info, drafts)) {
    if (row > std::numeric_limits<std::int64_t>::max() - size_per_token_)
      throw std::invalid_argument("Mamba host payload size overflows int64");
    size_per_token_ += row;
  }
  const auto layers = info.temporal.size(0) + static_cast<std::int64_t>(drafts.size());
  buffer_infos_.push_back(std::move(info));
  for (auto& draft : drafts) buffer_infos_.push_back(std::move(draft));
  auto make_state = [&](const at::Tensor& state) {
    std::vector<std::int64_t> dims{size, layers, 1};
    dims.insert(dims.end(), state.sizes().begin() + 2, state.sizes().end());
    auto row_bytes = product({product(at::IntArrayRef(dims).slice(1)),
                              static_cast<std::int64_t>(state.element_size())});
    return allocate_tensor(allocate, dims, state.scalar_type(), row_bytes);
  };
  temporal_buffer_ = make_state(buffer_infos_.front().temporal);
  for (const auto& c : buffer_infos_.front().conv) conv_buffers_.push_back(make_state(c));
  for (const auto& b : buffer_infos_)
    for (const auto& state : b.extra_checkpoint_buffers) {
      auto dims = state.sizes().vec();
      dims[0] = size;
      auto row_bytes = product({product(at::IntArrayRef(dims).slice(1)),
                                static_cast<std::int64_t>(state.element_size())});
      slot_state_buffers_.push_back(allocate_tensor(allocate, dims, state.scalar_type(), row_bytes));
    }
}

std::vector<at::Tensor> MambaPoolHost::get_hybrid_pool_buffer() const {
  std::vector<at::Tensor> result{temporal_buffer_};
  result.insert(result.end(), conv_buffers_.begin(), conv_buffers_.end());
  result.insert(result.end(), slot_state_buffers_.begin(), slot_state_buffers_.end());
  return result;
}
std::vector<std::int64_t> MambaPoolHost::get_mapping_lengths() const {
  std::vector<std::int64_t> result;
  for (const auto& b : get_hybrid_pool_buffer()) result.push_back(bytes(b));
  return result;
}
std::vector<at::Tensor> MambaPoolHost::page_tensors(std::int64_t index) const {
  check_index(index, logical_size());
  std::vector<at::Tensor> result{temporal_buffer_.select(0, index)};
  for (const auto& b : conv_buffers_) result.push_back(b.select(0, index));
  for (const auto& b : slot_state_buffers_) result.push_back(b.narrow(0, index, 1));
  return result;
}
at::Tensor MambaPoolHost::get_data_page(std::int64_t index, bool /*flat*/) const {
  auto tensors = page_tensors(index);
  for (auto& t : tensors) t = flat_bytes(t);
  return at::cat(tensors);
}
at::Tensor MambaPoolHost::get_dummy_flat_data_page() const {
  return at::zeros({size_per_token_}, dummy_page_options(at::kByte));
}
void MambaPoolHost::set_from_flat_data_page(std::int64_t index, const at::Tensor& data) {
  auto flat = flat_bytes(data);
  if (!slot_state_buffers_.empty() && flat.numel() != size_per_token_)
    throw std::invalid_argument("Mamba state page byte size mismatch: registered slot side states required");
  std::int64_t start = 0;
  for (const auto& tensor : page_tensors(index)) {
    auto n = bytes(tensor);
    // Slicing truncates, then view/reshape diagnoses a short component.
    auto part = flat.slice(0, start, start + n);
    start += n;
    if (part.storage_offset() % tensor.element_size()) part = part.clone();
    tensor.copy_(part.view(tensor.scalar_type()).reshape(tensor.sizes()));
  }
}
HostPageBufferMeta MambaPoolHost::get_page_buffer_meta(
    std::span<const std::int64_t> indices) const {
  if (!slot_state_buffers_.empty())
    throw std::invalid_argument("Mamba storage zero-copy does not carry registered slot side states; use whole pages");
  HostPageBufferMeta result;
  for (auto index : indices) {
    check_index(index, logical_size());
    for (const auto& b : get_hybrid_pool_buffer()) {
      const auto length = bytes(b) / logical_size();
      if (b.is_same(temporal_buffer_) && length == 0) continue;
      add_meta(result, b, index * length, length);
    }
  }
  return result;
}
bool MambaPoolHost::is_stride_page_aligned(std::int64_t alignment) const {
  if (alignment <= 0) throw std::invalid_argument("Host page alignment must be positive");
  if (!slot_state_buffers_.empty()) return false;
  for (const auto& b : get_hybrid_pool_buffer())
    if (reinterpret_cast<std::uintptr_t>(b.data_ptr()) % alignment ||
        (bytes(b) / logical_size()) % alignment) return false;
  return true;
}

MHATokenToKVPoolHost::MHATokenToKVPoolHost(std::int64_t size, std::int64_t page,
    MHAHostGeometry g, std::string layout, HostTensorAllocator allocate)
    : HostPayloadPool(size, page), geometry_(g), layout_(std::move(layout)) {
  (void)mha_host_bytes_per_token(g);
  std::vector<std::int64_t> dims;
  if (layout_ == "layer_first") dims = {2, g.layers, size, g.heads, g.head_dim};
  else if (layout_ == "page_first") dims = {2, size, g.layers, g.heads, g.head_dim};
  else if (layout_ == "page_first_direct") dims = {2, size / page, g.layers, page, g.heads, g.head_dim};
  else if (layout_ == "page_head") dims = {2, size / page, g.heads, page, g.layers, g.head_dim};
  else if (layout_ == "page_unified") {
    if (g.head_groups <= 0 || g.heads % g.head_groups ||
        product({g.heads / g.head_groups, g.head_dim,
                 static_cast<std::int64_t>(c10::elementSize(g.dtype))}) % 16)
      throw std::invalid_argument("page_unified head groups must divide heads with a 16-byte token row");
    dims = {size / page, g.head_groups, g.layers, 2, page, g.heads / g.head_groups, g.head_dim};
  } else throw std::invalid_argument("Unsupported MHA host layout: " + layout_);
  std::optional<std::int64_t> granularity;
  if (layout_ == "page_unified") granularity = product({page, get_size_per_token()});
  else if (layout_ == "page_first" || layout_ == "page_first_direct")
    granularity = product({page, get_ksize_per_token()});
  kv_buffer_ = allocate_tensor(allocate, dims, g.dtype, granularity);
}
std::int64_t mha_host_bytes_per_token(const MHAHostGeometry& g) {
  if (g.layers <= 0 || g.heads <= 0 || g.head_dim <= 0)
    throw std::invalid_argument("MHA host geometry must be positive");
  return product({2, g.layers, g.heads, g.head_dim,
                  static_cast<std::int64_t>(c10::elementSize(g.dtype))});
}
std::int64_t MHATokenToKVPoolHost::get_size_per_token() const {
  return mha_host_bytes_per_token(geometry_);
}
std::vector<at::Tensor> MHATokenToKVPoolHost::get_hybrid_pool_buffer() const {
  if (layout_ == "page_unified") return {kv_buffer_};
  return {kv_buffer_.select(0, 0), kv_buffer_.select(0, 1)};
}
at::Tensor MHATokenToKVPoolHost::get_data_page(std::int64_t index, bool flat) const {
  const auto page = logical_page_size();
  check_index(index, logical_size(), (layout_ == "layer_first" || layout_ == "page_first") ? page : 1);
  at::Tensor result;
  if (layout_ == "layer_first") result = kv_buffer_.narrow(2, index, page);
  else if (layout_ == "page_first") result = kv_buffer_.narrow(1, index, page);
  else if (layout_ == "page_unified") result = kv_buffer_.narrow(0, index / page, 1);
  else result = kv_buffer_.narrow(1, index / page, 1);
  return flat ? result.flatten() : result;
}
at::Tensor MHATokenToKVPoolHost::get_dummy_flat_data_page() const {
  return at::zeros({product({logical_page_size(), get_size_per_token()}) /
                    static_cast<std::int64_t>(c10::elementSize(geometry_.dtype))},
                   dummy_page_options(geometry_.dtype));
}
void MHATokenToKVPoolHost::set_from_flat_data_page(std::int64_t index, const at::Tensor& data) {
  auto page = get_data_page(index, false);
  page.copy_(data.reshape(page.sizes()));
}
HostPageBufferMeta MHATokenToKVPoolHost::get_page_buffer_meta(
    std::span<const std::int64_t> indices) const {
  if (layout_ == "page_unified") throw std::invalid_argument("Unsupported layout: page_unified");
  if (indices.size() % logical_page_size()) throw std::invalid_argument("Host metadata requires whole pages");
  HostPageBufferMeta result;
  const auto row = get_ksize_per_token() / geometry_.layers;
  const auto v_offset = get_ksize_per_token() * logical_size();
  for (std::size_t i = 0; i < indices.size(); i += logical_page_size()) {
    check_index(indices[i], logical_size(), logical_page_size());
    const auto layers = layout_ == "layer_first" ? geometry_.layers : 1;
    const auto stride = layout_ == "layer_first" ? row : get_ksize_per_token();
    for (std::int64_t layer = 0; layer < layers; ++layer) {
      const auto offset = indices[i] * stride + layer * logical_size() * row;
      for (auto base : {std::int64_t{0}, v_offset})
        add_meta(result, kv_buffer_, base + offset, logical_page_size() * stride);
    }
  }
  return result;
}
HostPageBufferMeta MHATokenToKVPoolHost::get_split_heads_page_buffer_meta(
    std::span<const std::int64_t> indices, std::int64_t split) const {
  if (layout_ != "page_head" || split <= 0 || geometry_.heads % split ||
      indices.size() % logical_page_size())
    throw std::invalid_argument("Split-head metadata requires page_head, whole pages and divisible heads");
  HostPageBufferMeta result;
  const auto row = get_ksize_per_token();
  const auto length = logical_page_size() * row / split;
  for (std::size_t i = 0; i < indices.size(); i += logical_page_size()) {
    check_index(indices[i], logical_size(), logical_page_size());
    for (std::int64_t head = 0; head < split; ++head)
      for (auto base : {std::int64_t{0}, row * logical_size()})
        add_meta(result, kv_buffer_, base + indices[i] * row + head * length, length);
  }
  return result;
}
bool MHATokenToKVPoolHost::is_stride_page_aligned(std::int64_t alignment) const {
  if (alignment <= 0) throw std::invalid_argument("Host page alignment must be positive");
  if (layout_ != "page_first" && layout_ != "page_first_direct" && layout_ != "page_head") return false;
  return reinterpret_cast<std::uintptr_t>(kv_buffer_.data_ptr()) % alignment == 0 &&
      (logical_page_size() * get_ksize_per_token()) % alignment == 0;
}

std::int64_t mla_host_bytes_per_token(const MLAHostGeometry& g) {
  if (g.layers <= 0 || g.kv_cache_dim <= 0)
    throw std::invalid_argument("MLA host geometry must be positive");
  return product({g.layers, g.kv_cache_dim,
                  static_cast<std::int64_t>(c10::elementSize(g.dtype))});
}
MLATokenToKVPoolHost::MLATokenToKVPoolHost(std::int64_t size, std::int64_t page,
    MLAHostGeometry g, std::string layout, HostTensorAllocator allocate, std::int64_t dcp)
    : HostPayloadPool(size, page, dcp), geometry_(g), layout_(std::move(layout)),
      size_(size), page_size_(page) {
  (void)mla_host_bytes_per_token(g);
  std::vector<std::int64_t> dims;
  if (layout_ == "layer_first") dims = {g.layers, size, 1, g.kv_cache_dim};
  else if (layout_ == "page_first") dims = {size, g.layers, 1, g.kv_cache_dim};
  else if (layout_ == "page_first_direct") dims = {size / page, g.layers, page, 1, g.kv_cache_dim};
  else if (layout_ == "page_unified") {
    if (product({g.kv_cache_dim, static_cast<std::int64_t>(c10::elementSize(g.dtype))}) % 16)
      throw std::invalid_argument("page_unified MLA requires a 16-byte token row");
    dims = {size / page, g.layers, page, g.kv_cache_dim};
  } else throw std::invalid_argument("Unsupported MLA host layout: " + layout_);
  const auto granularity = layout_ == "layer_first" ? std::optional<std::int64_t>{} :
      std::optional<std::int64_t>{product({page, get_size_per_token()})};
  kv_buffer_ = allocate_tensor(allocate, dims, g.dtype, granularity);
}
std::int64_t MLATokenToKVPoolHost::get_size_per_token() const {
  return mla_host_bytes_per_token(geometry_);
}
std::vector<std::int64_t> MLATokenToKVPoolHost::get_mapping_lengths() const {
  return {product({size_, get_size_per_token()})};
}
std::int64_t MLATokenToKVPoolHost::storage_page_index(std::int64_t index) const {
  if (logical_page_size() == page_size_) {
    check_index(index, logical_size(), (layout_ == "layer_first" || layout_ == "page_first") ? page_size_ : 1);
    return index;
  }
  check_index(index, logical_size(), logical_page_size());
  if (index % logical_page_size()) throw std::invalid_argument("Host storage index must be page aligned");
  return index / logical_page_size() * page_size_;
}
at::Tensor MLATokenToKVPoolHost::get_data_page(std::int64_t index, bool flat) const {
  index = storage_page_index(index);
  at::Tensor page;
  if (layout_ == "layer_first") page = kv_buffer_.narrow(1, index, page_size_);
  else if (layout_ == "page_first") page = kv_buffer_.narrow(0, index, page_size_);
  else page = kv_buffer_.narrow(0, index / page_size_, 1);
  return flat ? page.flatten() : page;
}
at::Tensor MLATokenToKVPoolHost::get_dummy_flat_data_page() const {
  return at::zeros({product({geometry_.layers, page_size_, geometry_.kv_cache_dim})},
                    dummy_page_options(geometry_.dtype));
}
void MLATokenToKVPoolHost::set_from_flat_data_page(std::int64_t index, const at::Tensor& data) {
  auto page = get_data_page(index, false);
  page.copy_(data.reshape(page.sizes()));
}
HostPageBufferMeta MLATokenToKVPoolHost::get_page_buffer_meta(
    std::span<const std::int64_t> indices) const {
  if (layout_ == "page_unified") throw std::invalid_argument("Unsupported layout: page_unified");
  if (indices.size() % logical_page_size()) throw std::invalid_argument("Host metadata requires whole pages");
  HostPageBufferMeta result;
  const auto row = get_size_per_token() / geometry_.layers;
  for (std::size_t i = 0; i < indices.size(); i += logical_page_size()) {
    const auto index = storage_page_index(indices[i]);
    if (layout_ == "layer_first") {
      for (std::int64_t layer = 0; layer < geometry_.layers; ++layer)
        add_meta(result, kv_buffer_, (index + layer * size_) * row, page_size_ * row);
    } else add_meta(result, kv_buffer_, index * get_size_per_token(), page_size_ * get_size_per_token());
  }
  return result;
}
bool MLATokenToKVPoolHost::is_stride_page_aligned(std::int64_t alignment) const {
  if (alignment <= 0) throw std::invalid_argument("Host page alignment must be positive");
  if (layout_ != "page_first" && layout_ != "page_first_direct") return false;
  return reinterpret_cast<std::uintptr_t>(kv_buffer_.data_ptr()) % alignment == 0 &&
      product({page_size_, get_size_per_token()}) % alignment == 0;
}

IndexHostGeometry index_host_geometry(const IndexKeyBufferInfo& info, std::int64_t page) {
  info.validate();
  if (page <= 0) throw std::invalid_argument("Index transfer page size must be positive");
  // Keep this order: kernel bytes / logical page coverage, then transfer
  // coverage. Compression and kernel pages need not have the same geometry.
  return {static_cast<std::int64_t>(info.buffers.size()),
          product({info.kernel_page_bytes() / info.page_size, page})};
}
namespace {
std::int64_t index_physical_pages(std::int64_t size, std::int64_t page,
                                  const IndexHostGeometry& g) {
  if (size <= 0 || page <= 0 || size % page || g.layers < 0 ||
      g.page_stride_bytes < 0 || g.page_stride_bytes % page)
    throw std::invalid_argument("Invalid index host page geometry");
  // (size + page + 1) // page: two padding pages when page_size == 1.
  if (size / page > std::numeric_limits<std::int64_t>::max() - 2)
    throw std::invalid_argument("Index host padding exceeds int64");
  return size / page + 1 + (page == 1);
}
}  // namespace
std::vector<std::int64_t> index_host_mapping_lengths(std::int64_t size,
    std::int64_t page, const IndexHostGeometry& g) {
  return {product({index_physical_pages(size, page, g), g.layers, g.page_stride_bytes})};
}
DSAIndexerPoolHost::DSAIndexerPoolHost(std::int64_t size, std::int64_t page,
    IndexHostGeometry g, std::string layout, HostTensorAllocator allocate, std::int64_t dcp)
    : HostPayloadPool(size, page, dcp), geometry_(g), layout_(std::move(layout)),
      size_(size), page_size_(page) {
  const auto pages = index_physical_pages(size, page, g);
  std::vector<std::int64_t> dims;
  std::optional<std::int64_t> granularity;
  if (layout_ == "layer_first") dims = {g.layers, pages, g.page_stride_bytes};
  else if (layout_ == "page_first" || layout_ == "page_first_direct") {
    dims = {pages, g.layers, 1, g.page_stride_bytes};
    granularity = product({g.layers, g.page_stride_bytes});
  } else throw std::invalid_argument("Unsupported index host layout: " + layout_);
  index_buffer_ = allocate_tensor(allocate, dims, at::kByte, granularity);
}
std::int64_t DSAIndexerPoolHost::get_size_per_token() const {
  return product({geometry_.layers, geometry_.page_stride_bytes}) / page_size_;
}
std::vector<std::int64_t> DSAIndexerPoolHost::get_mapping_lengths() const {
  return index_host_mapping_lengths(size_, page_size_, geometry_);
}
std::int64_t DSAIndexerPoolHost::storage_page_number(std::int64_t index) const {
  if (logical_page_size() == page_size_) {
    check_index(index, logical_size());
    return index / page_size_;
  }
  check_index(index, logical_size(), logical_page_size());
  if (index % logical_page_size()) throw std::invalid_argument("Host storage index must be page aligned");
  return index / logical_page_size();
}
at::Tensor DSAIndexerPoolHost::get_data_page(std::int64_t index, bool flat) const {
  auto page = index_buffer_.narrow(layout_ == "layer_first" ? 1 : 0, storage_page_number(index), 1);
  return flat ? page.flatten() : page;
}
at::Tensor DSAIndexerPoolHost::get_dummy_flat_data_page() const {
  return at::zeros({product({geometry_.layers, geometry_.page_stride_bytes})}, dummy_page_options(at::kByte));
}
void DSAIndexerPoolHost::set_from_flat_data_page(std::int64_t index, const at::Tensor& data) {
  auto page = get_data_page(index, false);
  page.copy_(data.reshape(page.sizes()));
}
HostPageBufferMeta DSAIndexerPoolHost::get_page_buffer_meta(
    std::span<const std::int64_t> indices) const {
  if (layout_ == "layer_first") throw std::invalid_argument("Unsupported layout: layer_first");
  if (indices.size() % logical_page_size()) throw std::invalid_argument("Host metadata requires whole pages");
  HostPageBufferMeta result;
  const auto stride = product({geometry_.layers, geometry_.page_stride_bytes});
  for (std::size_t i = 0; i < indices.size(); i += logical_page_size())
    add_meta(result, index_buffer_, storage_page_number(indices[i]) * stride, stride);
  return result;
}
bool DSAIndexerPoolHost::is_stride_page_aligned(std::int64_t alignment) const {
  if (alignment <= 0) throw std::invalid_argument("Host page alignment must be positive");
  if (layout_ == "layer_first") return false;
  return reinterpret_cast<std::uintptr_t>(index_buffer_.data_ptr()) % alignment == 0 &&
      product({geometry_.layers, geometry_.page_stride_bytes}) % alignment == 0;
}
std::vector<std::int64_t> paged_host_mapping_lengths(std::int64_t pages,
    const PagedHostGeometry& geometry, const std::string& layout) {
  const auto row = product({geometry.layers, geometry.item_bytes});
  if (layout == "layer_first")
    return std::vector<std::int64_t>(geometry.layers, product({pages, geometry.item_bytes}));
  if (layout != "page_first" && layout != "page_first_direct")
    throw std::invalid_argument("Unsupported paged host layout: " + layout);
  return {product({pages, row})};
}

PagedHostPool::PagedHostPool(std::int64_t pages, std::int64_t page_size,
    PagedHostGeometry geometry, std::string layout, HostTensorAllocator allocate)
    : PagedHostPool(pages, page_size, geometry, std::move(layout),
                    std::move(allocate), IndexOwnership::Owned) {}

PagedHostPool::PagedHostPool(std::int64_t pages, std::int64_t page_size,
    PagedHostGeometry geometry, std::string layout, HostTensorAllocator allocate,
    IndexOwnership ownership)
    : HostPayloadPool(product({pages, page_size}), page_size, 1, ownership),
      geometry_(geometry), layout_(std::move(layout)) {
  paged_host_mapping_lengths(pages, geometry_, layout_);
  if (layout_ == "layer_first") {
    for (std::int64_t i = 0; i < geometry_.layers; ++i)
      buffers_.push_back(allocate_tensor(allocate, {pages, geometry_.item_bytes},
                                         at::kByte, {}));
  } else {
    std::vector<std::int64_t> shape{pages, geometry_.layers};
    if (layout_ == "page_first_direct") shape.push_back(1);
    shape.push_back(geometry_.item_bytes);
    buffers_.push_back(allocate_tensor(allocate, shape, at::kByte,
                                       product({geometry_.layers, geometry_.item_bytes})));
  }
}
std::vector<std::int64_t> PagedHostPool::get_mapping_lengths() const {
  return paged_host_mapping_lengths(logical_size() / logical_page_size(), geometry_, layout_);
}
std::int64_t PagedHostPool::page_index(std::int64_t index) const {
  check_index(index, logical_size());
  return index / logical_page_size();
}
at::Tensor PagedHostPool::get_data_page(std::int64_t index, bool flat) const {
  const auto row = page_index(index);
  at::Tensor page;
  if (layout_ == "layer_first") {
    std::vector<at::Tensor> layers;
    for (const auto& buffer : buffers_) layers.push_back(buffer.select(0, row));
    page = at::stack(layers);
  } else {
    page = buffers_.front().select(0, row);
  }
  return flat ? page.flatten() : page;
}
at::Tensor PagedHostPool::get_dummy_flat_data_page() const {
  return at::zeros({product({geometry_.layers, geometry_.item_bytes})}, dummy_page_options(at::kByte));
}
void PagedHostPool::set_from_flat_data_page(std::int64_t index, const at::Tensor& data) {
  const auto row = page_index(index);
  if (layout_ == "layer_first") {
    auto page = data.view(at::kByte).reshape({geometry_.layers, geometry_.item_bytes});
    for (std::int64_t i = 0; i < geometry_.layers; ++i)
      buffers_[i].select(0, row).copy_(page.select(0, i));
  } else {
    auto page = buffers_.front().select(0, row);
    page.copy_(data.view(at::kByte).reshape(page.sizes()));
  }
}
HostPageBufferMeta PagedHostPool::get_page_buffer_meta(
    std::span<const std::int64_t> indices) const {
  if (indices.size() % logical_page_size())
    throw std::invalid_argument("Paged host metadata requires whole pages");
  HostPageBufferMeta result;
  for (std::size_t i = 0; i < indices.size(); i += logical_page_size()) {
    const auto row = page_index(indices[i]);
    if (layout_ == "layer_first") {
      for (const auto& buffer : buffers_)
        add_meta(result, buffer, row * geometry_.item_bytes, geometry_.item_bytes);
    } else {
      const auto stride = product({geometry_.layers, geometry_.item_bytes});
      add_meta(result, buffers_.front(), row * stride, stride);
    }
  }
  return result;
}
bool PagedHostPool::is_stride_page_aligned(std::int64_t alignment) const {
  if (alignment <= 0) throw std::invalid_argument("Host page alignment must be positive");
  if (layout_ == "layer_first") return false;
  return reinterpret_cast<std::uintptr_t>(buffers_.front().data_ptr()) % alignment == 0 &&
      product({geometry_.layers, geometry_.item_bytes}) % alignment == 0;
}

namespace {
PagedHostGeometry state_host_geometry(const std::vector<StateBufferInfo>& infos) {
  std::int64_t ring_size = 0, row_bytes = 0;
  for (std::size_t i = 0; i < infos.size(); ++i) {
    const auto& info = infos[i];
    // Descriptor validation belongs to the provider. Bind only the common
    // ring/row geometry here, before any host mapping is allocated.
    const auto bytes = info.pages.size(1);
    if (i && (info.ring_size != ring_size || bytes != row_bytes))
      throw std::invalid_argument("State host pools must share ring size and slot bytes");
    ring_size = info.ring_size;
    row_bytes = bytes;
  }
  return {static_cast<std::int64_t>(infos.size()), row_bytes};
}
}  // namespace

StateHostPool::StateHostPool(std::int64_t pages, std::int64_t page_size,
    std::vector<StateBufferInfo> infos, std::string layout, HostTensorAllocator allocate)
    : PagedHostPool(pages, page_size, state_host_geometry(infos), std::move(layout),
                    std::move(allocate), IndexOwnership::Borrowed),
      state_infos_(std::move(infos)),
      ring_size_(state_infos_.empty() ? 0 : state_infos_.front().ring_size) {}

HostIndices StateHostPool::alloc(std::int64_t) {
  throw std::logic_error("State host pool reuses SWA transfer indices and has no allocator");
}
std::int64_t StateHostPool::free(HostIndices) {
  throw std::logic_error("State host pool reuses SWA transfer indices and has no free list");
}
std::int64_t StateHostPool::available_size() const {
  throw std::logic_error("State host pool reuses SWA transfer indices and has no allocator");
}
}  // namespace qvac_grid
