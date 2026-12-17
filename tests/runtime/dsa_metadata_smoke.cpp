#include "qvac_grid/layers/attention/dsa_attention_backend.h"

#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAGuard.h>
#include <iostream>

using namespace qvac_grid;
int main() {
  if (!c10::cuda::device_count()) {
    std::cout << "QVAC_GRID_TEST_SKIPPED: CUDA required\n";
    return 77;
  }
  try {
    const at::Device device(at::kCUDA, 0);
    const c10::cuda::CUDAGuard guard(device);
    const c10::cuda::CUDAStreamGuard stream(c10::cuda::getStreamFromPool());
    DsaKvPoolDescriptor descriptor;
    descriptor.size = 256; descriptor.page_size = 256;
    descriptor.kv_lora_rank = 8; descriptor.index_head_dim = 128;
    descriptor.index_kpool = 4; descriptor.index_kpool_compress = true;
    descriptor.layer_ids = {0}; descriptor.max_running_requests = 2;
    DSATokenToKVPool pool(descriptor, device);
    RequestToTokenPool requests(2, 256, device);
    const auto options = at::TensorOptions().device(device).dtype(at::kInt);
    ForwardBatch batch;
    batch.forward_mode = ForwardMode::EXTEND; batch.batch_size = 2;
    batch.req_pool_indices_cpu = {1, 2}; batch.seq_lens_cpu = {10, 4};
    batch.extend_seq_lens_cpu = std::vector<std::int32_t>{3, 2};
    batch.req_pool_indices = at::arange(1, 3, options);
    batch.seq_lens = at::cat({at::full({1}, 10, options), at::full({1}, 4, options)});
    batch.extend_seq_lens = at::cat({at::full({1}, 3, options), at::full({1}, 2, options)});
    const auto build = [&] { return DsaAttentionBackend::build_metadata(pool, requests, batch, 2048); };
    // Warm allocator/operator state, then require metadata construction to
    // enqueue without a host synchronization (CUDA capture rejects one).
    auto warm = build();
    c10::cuda::getCurrentCUDAStream().synchronize();
    at::cuda::CUDAGraph graph;
    graph.capture_begin();
    auto metadata = build();
    graph.capture_end();
    graph.replay();
    const auto expanded = at::tensor({8, 9, 10, 3, 4}, at::kInt).to(device);
    const auto mapping = at::tensor({0, 0, 0, 1, 1}, at::kInt).to(device);
    if (!at::equal(metadata->expanded_seq_lens, expanded) ||
        !at::equal(metadata->indexer.query_to_batch, mapping) ||
        !at::equal(warm->expanded_seq_lens, expanded))
      throw std::runtime_error("DSA ragged prefill metadata differs from pinned sequence/batch mapping");
    std::cout << "PASS DSA ragged prefill device metadata and synchronization-free construction\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n'; return 1;
  }
}
