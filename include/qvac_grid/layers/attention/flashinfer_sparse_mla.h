#pragma once

#include "qvac_grid/kernels/package_kernels.h"
#include <ATen/ATen.h>
#include <tvm/ffi/container/array.h>

namespace qvac_grid {

// FlashInfer's FA3 BatchMLAPagedAttentionWrapper with one query per row.
// Each graph bucket owns its device schedules. Layers share the float scratch
// and consume the physical token table emitted by the pooled indexer.
class FlashInferSparseMla {
 public:
  struct Schedule {
    tvm::ffi::Array<std::int64_t> info;
    at::Tensor workspace, work_rows, start, upper_end, end, kv_length;
    std::int64_t rows;
  };
  using Plan = std::vector<Schedule>;

  FlashInferSparseMla(const PackageKernels&, std::int64_t heads,
      std::int64_t latent_dim, std::int64_t width);
  Plan plan(std::int64_t rows) const;
  void update(const Plan&, const at::Tensor& exact_lengths) const;
  at::Tensor forward(const Plan&, const at::Tensor& query, const at::Tensor& cache,
      const at::Tensor& topk, double sm_scale, double kv_scale) const;

 private:
  Schedule plan_chunk(std::int64_t rows) const;
  std::int64_t heads_, dim_, width_, chunk_rows_;
  at::Tensor float_workspace_, planning_workspace_;
  TVMFFISafeCallType plan_, run_;
};
}  // namespace qvac_grid
