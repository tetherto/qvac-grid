#pragma once
#include "qvac_grid/distributed/nccl_group.h"

namespace qvac_grid {
// The caller transfers ownership of partials for this collective. The result
// aliases its rank-major receive slot, so the global partials are consumed.
inline at::Tensor reduce_scatter_owned_rows(NcclGroup& group, at::Tensor partials) {
  const auto world = group.world_size();
  TORCH_CHECK(partials.dim() == 2 && partials.is_contiguous() && partials.size(0) % world == 0,
              "in-place reduce-scatter requires equal contiguous row slots");
  const auto rows = partials.size(0) / world;
  auto local = partials.narrow(0, group.rank() * rows, rows);
  group.reduce_scatter_tensor(local, partials);
  return local;
}
}  // namespace qvac_grid
