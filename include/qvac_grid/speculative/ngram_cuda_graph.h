#pragma once

#include "qvac_grid/model_executor/cuda_graph_init.h"

namespace qvac_grid {
class ModelRunner;
// The NGRAM target-verify CUDA graph buffers, using the existing shared
// graph owner. The target model wires its resolved buckets and node budget.
CudaGraphInit::Verify ngram_target_graph_init(ModelRunner&,
    std::vector<std::int64_t> batch_sizes, std::int64_t width);
}  // namespace qvac_grid
