#include "qvac_grid/mem_cache/device_pool_info.h"

#include <limits>
#include <set>
#include <stdexcept>
#include <utility>

namespace qvac_grid {
namespace {
std::int64_t multiply(std::int64_t a, std::int64_t b) {
  if (a < 0 || b < 0 || (b && a > std::numeric_limits<std::int64_t>::max() / b))
    throw std::invalid_argument("Device pool byte geometry exceeds int64");
  return a * b;
}
std::int64_t index_page_bytes(IndexKeyLayout layout, std::int64_t count) {
  switch (layout) {
    case IndexKeyLayout::PAGED_FP8_KEYS_WITH_SCALES: return multiply(count, 128 + 4);
    case IndexKeyLayout::PAGED_FP4_KEYS_WITH_SCALES: return multiply(count, 64 + 4);
    default: throw std::invalid_argument("Unsupported paged index key layout");
  }
}
}  // namespace

std::int64_t IndexKeyBufferInfo::page_bytes() const {
  if (compress_ratio <= 0) throw std::invalid_argument("Invalid index compression ratio");
  if (key_layout == IndexKeyLayout::KEY_ROWS) {
    if (buffers.empty() || !buffers.front().defined() || buffers.front().dim() < 1 ||
        !buffers.front().size(0))
      throw std::invalid_argument("Index key rows require a nonempty buffer");
    return multiply(buffers.front()[0].nbytes(), page_size / compress_ratio);
  }
  return index_page_bytes(key_layout, page_size / compress_ratio);
}
std::int64_t IndexKeyBufferInfo::kernel_page_bytes() const {
  if (key_layout == IndexKeyLayout::KEY_ROWS) return page_bytes();
  if (compress_ratio <= 0) throw std::invalid_argument("Invalid index compression ratio");
  return index_page_bytes(key_layout, kernel_page_size.value_or(page_size / compress_ratio));
}
void IndexKeyBufferInfo::validate(DevicePoolLayerIds ids) const {
  if (ids && ids->size() != buffers.size())
    throw std::invalid_argument("Index model layers must match buffers");
  if (page_size <= 0 || compress_ratio <= 0 || page_size % compress_ratio)
    throw std::invalid_argument("Index page coverage must be divisible by compression ratio");
  if (key_layout != IndexKeyLayout::KEY_ROWS &&
      key_layout != IndexKeyLayout::PAGED_FP8_KEYS_WITH_SCALES &&
      key_layout != IndexKeyLayout::PAGED_FP4_KEYS_WITH_SCALES)
    throw std::invalid_argument("Unsupported index key layout");
  if (buffers.empty()) throw std::invalid_argument("Index input requires at least one buffer");
  const auto& first = buffers.front();
  if (!first.defined()) throw std::invalid_argument("Index buffer is absent");
  if (key_layout == IndexKeyLayout::KEY_ROWS) {
    if (kernel_page_size)
      throw std::invalid_argument("Key-row index keys use full-KV page coverage");
    const auto rows = page_size / compress_ratio;
    for (const auto& b : buffers)
      if (!b.defined() || b.dim() != 3 || b.size(0) <= 0 || b.size(1) <= 0 ||
          b.size(2) <= 0 || b.size(0) % rows ||
          b[0].nbytes() != first[0].nbytes() || b.device() != first.device() ||
          !b.is_contiguous())
        throw std::invalid_argument("Index key rows require contiguous complete pages with matching row bytes/device");
    return;
  }
  const auto bytes = page_bytes(), kernel_bytes = kernel_page_bytes();
  if (kernel_bytes <= 0 || bytes % kernel_bytes)
    throw std::invalid_argument("Index rows must contain whole kernel pages");
  for (const auto& b : buffers)
    if (!b.defined() || b.scalar_type() != at::kByte || b.dim() != 2 ||
        b.size(0) == 0 || b.size(1) != bytes || !b.is_contiguous() ||
        b.device() != first.device())
      throw std::invalid_argument("Index buffer requires contiguous uint8 pages with matching geometry/device");
}
std::vector<at::Tensor> IndexKeyBufferInfo::page_views() const {
  if (key_layout == IndexKeyLayout::PAGED_FP8_KEYS_WITH_SCALES) return buffers;
  std::vector<at::Tensor> result;
  for (const auto& b : buffers) result.push_back(b.view(at::kByte).reshape({-1, page_bytes()}));
  return result;
}
void MLABufferInfo::validate(DevicePoolLayerIds ids) const {
  if (ids && ids->size() != layer_indices.size())
    throw std::invalid_argument("MLA model layers differ from physical buffer slots");
  std::set<std::int64_t> seen;
  for (const auto i : layer_indices)
    if (i < 0 || i >= device_layer_num || !seen.insert(i).second)
      throw std::invalid_argument("MLA physical slots are duplicate or outside the device pool");
  if (const auto* rows = std::get_if<std::vector<at::Tensor>>(&buffers)) {
    if (rows->size() != layer_indices.size())
      throw std::invalid_argument("MLA buffers differ from physical slots");
    for (const auto& t : *rows)
      if (!t.defined() || t.dim() != 3 || t.size(1) != 1 ||
          t.scalar_type() != dtype || t.device() != device)
        throw std::invalid_argument("MLA requires [token, 1, width] with declared dtype/device");
  } else {
    const auto& split = std::get<MLASplitBuffers>(buffers);
    if (split.index_k.defined() &&
        (split.index_k.dim() == 0 || split.index_k.size(0) !=
         static_cast<std::int64_t>(split.index_layer_indices.size())))
      throw std::invalid_argument("MLA split index buffers differ from index layer slots");
  }
}
PagedBufferInfo PagedBufferInfo::from_buffers(std::vector<at::Tensor> buffers,
    std::int64_t page_slots, std::string layout, std::int64_t compress_ratio) {
  if (buffers.empty()) throw std::invalid_argument("Paged region requires a buffer");
  // Preserve tensor element type and stride. Construction describes the first
  // physical page; it neither repacks nor validates transfer layouts.
  const auto bytes = multiply(buffers.front()[0].numel(), buffers.front().element_size());
  if (compress_ratio < 0) throw std::invalid_argument("Paged region ratio must be nonnegative");
  return {std::move(buffers), bytes, page_slots, std::move(layout), compress_ratio};
}

void DevicePoolInfo::validate() const {
  std::set<std::int64_t> seen;
  for (const auto id : layer_ids)
    if (id < 0 || !seen.insert(id).second)
      throw std::invalid_argument(pool_name + ": invalid model layers");
}
}  // namespace qvac_grid
