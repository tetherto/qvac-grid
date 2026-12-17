#pragma once

#include <c10/cuda/CUDAStream.h>

#include <cstddef>

namespace qvac_grid {

// DeepSeek V4 gives the model one five-stream pool.  The
// first three streams overlap KV, compressor, and indexer work; stream zero
// is also used by the shared-expert branch. The final two streams overlap
// the indexer query and weight projections with its compressor.
[[nodiscard]] c10::cuda::CUDAStream deepseek_v4_alt_stream(
    int device, std::size_t index);

[[nodiscard]] bool cuda_stream_is_capturing(
    const c10::cuda::CUDAStream& stream);

void check_deepseek_cuda(cudaError_t status, const char* operation);

}  // namespace qvac_grid
