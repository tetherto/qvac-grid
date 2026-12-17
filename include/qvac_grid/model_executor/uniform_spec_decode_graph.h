#pragma once

#include "qvac_grid/model_executor/model_runner.h"
#include "qvac_grid/layers/attention/paged_attention_backend.h"

namespace qvac_grid {
// Uniform target/draft input buffers of the decode CUDA graph. The existing
// runner owns capture/replay; the spec algorithm supplies its metadata type.
struct UniformSpecGraphConfig {
  std::shared_ptr<NcclGroup> capture_group;
  std::int64_t embedding_size = 0;
  at::ScalarType embedding_dtype = at::kBFloat16;
  CaptureHiddenMode capture_hidden_mode = CaptureHiddenMode::NULL_MODE;
  std::function<std::shared_ptr<PagedAttentionSpecInput>(
      const at::Tensor&, const at::Tensor&, std::int64_t)> make_spec;
};
CudaGraphInit make_uniform_spec_decode_graph_init(ModelRunner&,
    std::vector<std::int64_t> batch_sizes, std::int64_t token_width,
    UniformSpecGraphConfig);
}  // namespace qvac_grid
