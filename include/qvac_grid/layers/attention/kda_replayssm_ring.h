#pragma once

#include <ATen/ATen.h>

namespace qvac_grid {

// Raw verify inputs in positional scratch rows. A commit starts from the
// working checkpoint and folds the accepted prefix of each row.
struct KDAReplaySSMRing {
  at::Tensor raw_v, raw_k, gate, beta;

  [[nodiscard]] bool defined() const noexcept { return raw_v.defined(); }
  [[nodiscard]] KDAReplaySSMRing layer(std::int64_t index) const {
    return {raw_v.select(0, index), raw_k.select(0, index),
            gate.select(0, index), beta.select(0, index)};
  }
};

}  // namespace qvac_grid
