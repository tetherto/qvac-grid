#pragma once

#include <ATen/core/Tensor.h>
#include <memory>
#include <vector>

namespace qvac_grid {

// Image rescale and normalize. Each processor owns a ten-entry fused-constant
// cache, independently of image artifacts.
class ImageNormalization {
 public:
  ImageNormalization();
  at::Tensor rescale_and_normalize(at::Tensor images, bool do_rescale,
      double rescale_factor, bool do_normalize, const std::vector<float>& mean,
      const std::vector<float>& std) const;
 private:
  struct Impl;
  std::shared_ptr<Impl> impl_;
};

} // namespace qvac_grid
