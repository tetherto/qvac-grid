#pragma once
#include <ATen/ATen.h>

namespace qvac_grid {
// The two graph-visible scale tensors occupy fixed offsets within a slab.
// Serialize their actual byte layouts, including the gap between them.
inline at::Tensor pack_expert_scale_image(const at::Tensor& first, const at::Tensor& second,
                                          int64_t second_offset, bool pinned) {
  TORCH_CHECK(first.is_contiguous() && second.is_contiguous() &&
              second_offset >= 0 && static_cast<size_t>(second_offset) >= first.nbytes(),
              "overlapping or strided expert scales");
  const auto size = second_offset + static_cast<int64_t>(second.nbytes());
  auto host = at::empty({size}, at::TensorOptions().device(at::kCPU).dtype(at::kByte)
                                    .pinned_memory(pinned));
  auto store = [&](const at::Tensor& source, int64_t offset) {
    auto bytes = source.view(at::kByte).flatten();
    host.narrow(0, offset, bytes.numel()).copy_(bytes);
  };
  store(first, 0);
  const int64_t end_first = first.nbytes();
  host.narrow(0, end_first, second_offset - end_first).zero_();
  store(second, second_offset);
  return host;
}
}  // namespace qvac_grid
