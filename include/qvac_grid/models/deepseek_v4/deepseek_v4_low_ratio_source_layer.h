#pragma once
#include "qvac_grid/models/deepseek_v41/deepseek_v41_cache_ops.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_low_ratio_compressor.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_low_ratio_indexer.h"
#include "qvac_grid/models/deepseek_v41/deepseek_v41_kv_pool.h"
#include "qvac_grid/models/deepseek_v41/deepseek_v41_fused_kernels.h"
#include <vector>
namespace qvac_grid {
// Source-only low-ratio backend boundary. A reader layer never instantiates
// this object and reads its pool's aliased source buffers instead.
class DeepseekV41SourceLayer {
 public:
  DeepseekV41SourceLayer(DeepseekV41Parameters& parameters,const json::Value& config,
      const PackageKernels& kernels,DeepseekV41KvPool& pool,std::int64_t layer,
      std::int64_t page_size,at::Tensor freqs_real,bool dump_rank=false);
  void forward(const at::Tensor& input,const at::Tensor& requests,
      const at::Tensor& positions,const at::Tensor& raw_locations,
      const at::Tensor& compressed_locations,bool decode,
      std::int64_t draft_len=0,const at::Tensor& extend_start={},
      const at::Tensor& extend_lengths={}) const;
  // True when the package's c1/c2 compressor and index-K store records are
  // used (SM103 package).
  [[nodiscard]] bool fused() const { return fused_; }
 private:
  // The fused compressor stores c1/c2 after RMSNorm and RoPE, then
  // normalizes, rotates, packs and stores index-K. draft_len > 1 is static verify.
  void forward_fused(const at::Tensor& input,const at::Tensor& requests,
      const at::Tensor& positions,const at::Tensor& raw_locations,
      const at::Tensor& compressed_locations,bool decode,std::int64_t draft_len,
      const at::Tensor& extend_start,const at::Tensor& extend_lengths) const;
  DeepseekV41FusedKernels fused_kernels_;
  bool fused_{};
  const PackageKernels* kernels_;
  DeepseekV41KvPool* pool_;
  std::int64_t layer_,ratio_,page_,rope_;
  at::Tensor freqs_;
  bool dump_rank_{};
  std::string fused_compress_;
  std::unique_ptr<DeepseekV41Compressor> compressor_;
  DeepseekV41Indexer indexer_;
  DeepseekV41CacheOps cache_;
};
}  // namespace qvac_grid
