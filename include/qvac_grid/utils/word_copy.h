#pragma once
#include <ATen/ATen.h>
#include <algorithm>
namespace qvac_grid {
// Whether `t` can be viewed as `width`-byte words along its last dimension.
[[nodiscard]] inline bool viewable_as_words(const at::Tensor& t, std::int64_t width) {
  const auto item = static_cast<std::int64_t>(t.element_size());
  if (!t.defined() || t.dim() == 0 || t.numel() == 0 || t.is_complex() || item >= width) return false;
  const auto n = width / item;
  if (t.size(-1) % n || t.stride(-1) != 1 || t.storage_offset() % n) return false;
  const auto strides = t.strides();
  return std::all_of(strides.begin(), strides.end() - 1, [n](auto s) { return s % n == 0; });
}
// t.contiguous(), copied as 16-byte words when the layout allows it: the
// element-wise strided copy of a 2-byte type is bound by element count, not
// by memory bandwidth. The bits are those of contiguous().
[[nodiscard]] inline at::Tensor contiguous_by_words(const at::Tensor& t) {
  if (t.is_contiguous() || !viewable_as_words(t, 16)) return t.contiguous();
  return t.view(at::kComplexDouble).contiguous().view(t.scalar_type());
}
}  // namespace qvac_grid
