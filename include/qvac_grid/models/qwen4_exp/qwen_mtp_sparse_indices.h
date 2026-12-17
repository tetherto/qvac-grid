#pragma once

#include <ATen/ATen.h>
#include <cstdint>
#include <stdexcept>

namespace qvac_grid {

// The MTP draft's shared sparse indices: the frozen draft-extend selection
// followed by every position drafted since capture, with future tail columns
// masked out.
inline at::Tensor lookup_mtp_sparse_indices(
    const at::Tensor& frozen, const at::Tensor& captured_lengths,
    const at::Tensor& current_positions, std::int64_t tail_width) {
  if (frozen.dim() != 2 || captured_lengths.dim() != 1 ||
      current_positions.dim() != 1 || captured_lengths.size(0) != frozen.size(0) ||
      current_positions.size(0) != frozen.size(0) || tail_width <= 0)
    throw std::invalid_argument("invalid MTP shared sparse-index lookup");
  const auto options = frozen.options().dtype(at::kLong);
  const auto tail = captured_lengths.to(options).unsqueeze(1) +
                    at::arange(tail_width, options).unsqueeze(0);
  return at::cat({frozen, at::where(
      tail <= current_positions.to(options).unsqueeze(1), tail, -1)
      .to(frozen.scalar_type())}, 1);
}

}  // namespace qvac_grid
