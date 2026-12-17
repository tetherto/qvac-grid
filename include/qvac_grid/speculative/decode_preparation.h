#pragma once
#include <ATen/ATen.h>
#include <functional>
#include <span>
#include <vector>

namespace c10::cuda { class CUDAStream; }
namespace qvac_grid {
class HybridPrefixCache;
struct HybridCacheRequest;

// Borrowed scheduler services for SpecInput::prepare_for_decode. Neither this
// view nor the draft input owns an allocator, request table or CUDA stream.
struct SpecDecodePreparation {
  HybridPrefixCache& cache;
  const std::vector<HybridCacheRequest*>& rows;
  std::span<const std::int64_t> top_ks, swa_seqlens;
  std::int64_t block_size = 0, row_capacity = 0, headroom_pages = 0;
  bool hisparse = false;
  at::Device device = at::kCPU;
  const c10::cuda::CUDAStream* plan_stream = nullptr;
  std::function<bool(std::int64_t)> tokens_fit;
  // Existing scheduler placement and SWA mapping publication, on the current
  // (optionally plan) stream, after physical allocation and before counters.
  std::function<void()> publish_locations;
};

// Prepared bounds returned to the native scheduler; allocation and streams
// remain scheduler/pool-owned. Tensor storage belongs to the input.
struct SpecDecodePreparedLengths {
  at::Tensor batch_seq_lens_cpu, cur_kv_lens_cpu, nxt_kv_lens_cpu;
  at::Tensor cur_kv_lens, nxt_kv_lens;
  std::int64_t committed_seq_lens_sum = 0, nxt_kv_lens_sum = 0;
  std::int64_t num_needed_tokens = 0;
};

}  // namespace qvac_grid
