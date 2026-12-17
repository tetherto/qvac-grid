#pragma once

#include <ATen/ATen.h>

namespace qvac_grid {
inline at::Tensor humming_split_input(const at::Tensor& gate_up, int64_t logical, int64_t packed) {
  TORCH_CHECK(gate_up.dim() == 2 && logical > 0 && packed >= logical &&
              gate_up.size(1) >= 2 * logical, "invalid Humming split input");
  auto input = gate_up.narrow(1, 0, 2 * logical);
  if (packed == logical) return input.contiguous();
  return at::replication_pad1d(input.reshape({gate_up.size(0), 2, logical}),
                               {0, packed - logical}).view({gate_up.size(0), 2 * packed});
}
}
