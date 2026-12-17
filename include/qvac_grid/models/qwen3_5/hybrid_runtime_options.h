#pragma once

#include "qvac_grid/layers/attention/linear_attn_backend.h"

#include "qvac_grid/sampling/sampling_backend.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace qvac_grid {

// Serving limits of a Qwen3.5-family hybrid (linear + full attention) model,
// from ModelRuntimeContext and the package. Qwen3_5ExecutableModel resolves
// the sizes left at 0 (memory sizing) and the decode graph buckets.
struct HybridRuntimeOptions {
  int device = 0;
  std::string attention_backend = "flashinfer";
  LinearAttnBackendOptions linear_attention;
  std::string prefill_attention_backend, decode_attention_backend;
  std::int64_t context_length = 0;
  std::int64_t max_total_tokens = 0;      // KV token slots (page size 1); 0 = sized from memory
  double mem_fraction_static = 0.0;       // resolved --mem-fraction-static
  bool multimodal = false;                // checkpoint has a vision tower
  std::size_t max_running_requests = 0;
  std::int64_t chunked_prefill_size = 8192;
  std::int64_t max_prefill_tokens = 16384;
  std::int64_t mamba_cache_size = 0;      // recurrent state slots
  // Prefix cache (mamba_scheduler_strategy=extra_buffer): checkpoint grids
  // lcm(mamba_cache_chunk_size, page_size) and lcm(that, mamba_track_interval).
  bool disable_radix_cache = false;
  std::string mamba_radix_cache_strategy = "auto";
  bool enable_mamba_extra_buffer = true;
  bool overlap_schedule = true;
  std::int64_t mamba_checkpoint_grid = 64;
  std::int64_t mamba_track_interval = 256;
  // Breakable prefill CUDA graph token buckets (empty: eager prefill).
  std::vector<std::int64_t> prefill_graph_buckets;
  // Decode CUDA graph batch sizes (empty: eager decode). With decode_graphs
  // the engine derives them (decode_graph_batch_sizes up to
  // decode_graph_max_bs) once max_running_requests is final.
  std::vector<std::int64_t> decode_graph_buckets;
  std::string decode_graph_batch_sizes;  // explicit CSV; resolved after pool sizing
  bool decode_graphs = false;
  std::int64_t decode_graph_max_bs = 0;
  // --mamba-full-memory-ratio (default 0.9); mamba_cache_size 0
  // sizes the recurrent pool from free memory with it.
  double mamba_full_memory_ratio = 0.9;
  // --random-seed; one is drawn at random when it is not set.
  std::optional<std::uint64_t> random_seed;
  SamplingBackend sampling_backend = SamplingBackend::kFlashInfer;  // --sampling-backend
  bool enable_mixed_chunk = false;
  bool enable_priority_scheduling = false;
  bool schedule_low_priority_values_first = false;
  double schedule_conservativeness = 1.0;
  // EAGLE (NEXTN) MTP speculative decoding; 0 steps = off.
  std::int64_t speculative_num_steps = 0;
  std::int64_t speculative_eagle_topk = 0;
  std::int64_t speculative_num_draft_tokens = 0;
  // --speculative-adaptive: the startup steps above, one runtime state per
  // candidate; pools and buffers size for the widest candidate.
  bool speculative_adaptive = false;
  std::filesystem::path speculative_adaptive_config;
  std::string speculative_adaptive_policy = "acceptance";
  std::int64_t speculative_max_num_draft_tokens = 0;
};

}  // namespace qvac_grid
