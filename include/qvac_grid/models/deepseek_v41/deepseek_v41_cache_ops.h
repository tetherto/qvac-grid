#pragma once
#include "qvac_grid/kernels/package_kernels.h"
namespace qvac_grid {
// Hopper cache operations. Locations are allocated/validated by the model
// backend; index slots use split payload/scales inside each page.
class DeepseekV41CacheOps {
 public:
  explicit DeepseekV41CacheOps(const PackageKernels& kernels);
  void store_index(const at::Tensor& keys, at::Tensor cache,
                   const at::Tensor& locations,std::int64_t page_size) const;
  std::pair<at::Tensor,at::Tensor> gather_index(const at::Tensor& cache,
                   const at::Tensor& slots,std::int64_t page_size) const;
  at::Tensor dequant_index(const at::Tensor& cache,const at::Tensor& slots,
                          std::int64_t page_size) const;
  void store_compressed(const at::Tensor& latent,at::Tensor cache,
                   const at::Tensor& slots,std::int64_t page_size) const;
  struct PairResult { at::Tensor pooled, positions, locations; };
  // Packed extend may cross a pending pair or wrap the ring many times.
  std::pair<at::Tensor,at::Tensor> extend_partners(const at::Tensor& kv,
      const at::Tensor& scores,const at::Tensor& requests,
      const at::Tensor& positions,const at::Tensor& padding,
      at::Tensor state,std::int64_t ring_size) const;
  PairResult decode_pair(const at::Tensor& kv,const at::Tensor& score,
      const at::Tensor& positions,const at::Tensor& raw_locations,
      const at::Tensor& compressed_locations,const at::Tensor& requests,
      at::Tensor state,std::int64_t ring_size) const;
 private:
  const PackageKernels* kernels_;
  at::Tensor index_dequant_table_;
};
}  // namespace qvac_grid
