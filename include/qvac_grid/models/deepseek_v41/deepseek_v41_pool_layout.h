#pragma once
#include "qvac_grid/model_executor/pool_configurator.h"
#include <cstdint>
#include <vector>
namespace qvac_grid {
// CUDA paged-pool geometry from the checkpoint and package. The shared
// DSV4PoolConfigurator sizes it; the pool only allocates.
struct DeepseekV41PoolOptions {
  std::vector<std::int64_t> compress_ratios;
  std::vector<std::int64_t> kv_source_layer_ids;
  std::int64_t page_size{256};
  std::int64_t kv_page_alignment{576};
  std::int64_t index_page_size{64};
  // Index keys as FP4 (index_head_dim / 2 bytes plus one UE8M0 scale per
  // 32 values), for packages with the SM100 FP4 indexer; otherwise FP8
  // keys with one FP32 scale per 128 values.
  bool fp4_index{false};
  std::int64_t head_dim{}, rope_dim{}, index_head_dim{}, window{};
  std::int64_t speculative_num_draft_tokens{};
  bool disaggregation_decode{false};
  std::int64_t disaggregation_decode_extra_slots{0};
};
struct DeepseekV41PoolSizes {
  std::int64_t full_tokens{}, swa_tokens{}, max_running_requests{};
  std::int64_t c2_state_rows{};
};
// The model geometry DSV4PoolConfigurator reads; callers add the scheduler
// bags (context, requests, chunking, ratio, radix, overlap, speculative).
inline DSV4PoolConfigurator::Options deepseek_v41_pool_geometry(const DeepseekV41PoolOptions& o) {
  DSV4PoolConfigurator::Options sizing;
  sizing.compress_ratios=o.compress_ratios;sizing.kv_source_layer_ids=o.kv_source_layer_ids;
  sizing.qk_nope_head_dim=o.head_dim-o.rope_dim;sizing.qk_rope_head_dim=o.rope_dim;
  sizing.index_head_dim=o.index_head_dim;sizing.sliding_window=o.window;
  sizing.page_size=o.page_size;sizing.kv_page_alignment=o.kv_page_alignment;
  sizing.index_page_size=o.index_page_size;sizing.fp4_index=o.fp4_index;
  sizing.disaggregation_decode=o.disaggregation_decode;
  sizing.disaggregation_decode_extra_slots=o.disaggregation_decode_extra_slots;
  return sizing;
}
}  // namespace qvac_grid
