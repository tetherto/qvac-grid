#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string_view>
#include <vector>

#include "qvac_grid/model_executor/decode_graph_schedule.h"

namespace qvac_grid {
namespace json { class Value; }

// Server defaults that depend on the GPU's memory: the chunked prefill size,
// the decode CUDA graph sizes and the KV cache budget.

struct GpuMemoryTier {
  std::int64_t chunked_prefill_size = 0;
  std::int64_t decode_graph_max_bs = 0;
};

// get_device_memory_capacity on CUDA: nvidia-smi memory.total, falling back
// to cudaMemGetInfo's total (integrated GPUs report no memory.total). MiB.
[[nodiscard]] double device_memory_capacity_mib(int device);
// get_available_gpu_memory: host MemAvailable on integrated GPUs (unified
// memory), otherwise cudaMemGetInfo's free bytes.
[[nodiscard]] std::int64_t available_device_memory_bytes(int device);

[[nodiscard]] GpuMemoryTier gpu_memory_tier(double gpu_mem_mib, std::int64_t tp_size);

// Tokens reserved for the RoPE cache of long sequences, with the default
// safety margin and alignment. Models use this when accounting for omitted
// caches.
[[nodiscard]] std::int64_t rope_cache_reserve_tokens(
    std::int64_t context_length, std::int64_t speculative_steps = 0,
    std::int64_t speculative_draft_tokens = 0);
struct VisionTowerShape {
  std::int64_t num_hidden_layers = 24;
  std::int64_t hidden_size = 1024;
};

// VLM memory sizing reads these two optional vision_config fields, falling
// back to 24 and 1024, and profiles with the visual weights resident. A
// checkpoint with language_model_only=true skips the visual weights and is
// therefore not a VLM for sizing. Text-only model implementations charge
// resident visual weights explicitly in every other case.
[[nodiscard]] std::optional<VisionTowerShape>
checkpoint_vision_tower_shape(
    const std::filesystem::path& model_directory);
// Reads the loaded HF config, after its normalization. Flat
// vision fields do not create a nested vision_config for the VLM adjustment.
[[nodiscard]] std::optional<VisionTowerShape>
checkpoint_vision_tower_shape(const json::Value& config);
struct MemFractionInputs {
  double gpu_mem_mib = 0;
  std::int64_t activation_tokens = 0;  // max(chunked_prefill_size, 2048)
  std::int64_t tp_size = 1;
  std::int64_t pp_size = 1;
  std::int64_t decode_graph_max_bs = 0;       // 0 when decode graphs are off
  std::int64_t prefill_graph_buckets = 0;     // 0 when prefill graphs are off
  bool prefill_graph_uses_mla = false;        // MLA reserves fixed FA3 headroom
  // reserve_for_graph_mb's attention-DP padding: decode max_bs whatever the
  // decode phase backend, times attn_dp_size.
  std::int64_t attn_dp_size = 1;
  std::int64_t dp_decode_graph_max_bs = 0;
  std::optional<VisionTowerShape> vision;     // multimodal checkpoints
};
// Default --mem-fraction-static.
[[nodiscard]] double default_mem_fraction_static(const MemFractionInputs& inputs);

struct KvTokenBudgetInputs {
  std::int64_t pre_model_load_available_bytes = 0;
  std::int64_t available_bytes = 0;  // after the weights are resident
  double mem_fraction_static = 0;
  bool multimodal = false;           // SGLANG_VLM_CACHE_SIZE_MB reserve
  // Weights charged as resident at profiling time although this runtime does
  // not load them: the vision tower of a multimodal checkpoint, and an EAGLE
  // draft's own embedding and lm_head (shared with the target only after the
  // profile).
  std::int64_t omitted_resident_bytes = 0;
  std::int64_t recurrent_slots = 0;  // max_mamba_cache_size (+1 padding slot)
  std::int64_t recurrent_slot_bytes = 0;
  // Speculative decoding: the per-draft-token state scratch charged before
  // the pool.
  std::int64_t speculative_scratch_bytes = 0;
  std::int64_t kv_cell_bytes = 0;    // KV bytes per token over all layers
  std::int64_t page_size = 1;
};
// The memory (GiB) left for the recurrent pool and the KV cache once the
// weights are resident.
[[nodiscard]] double default_rest_memory_gib(const KvTokenBudgetInputs& inputs);
// Serving profile boundary: reject a non-positive budget with its measured
// inputs and shortfall, rather than changing placement or pool geometry.
[[nodiscard]] double profile_available_memory_gib(const KvTokenBudgetInputs& inputs);
// Auto-fit (no --max-mamba-cache-size): the recurrent pool gets
// rest * ratio / (1 + ratio) of the rest memory. Without speculation each slot
// (plus the padding slot) costs one request's state; with speculation the pool
// and the draft-token scratch are solved jointly:
// (K + 1) * per_req + (K / mamba_ratio + 1) * draft_tokens * per_req.
[[nodiscard]] std::int64_t default_mamba_cache_size(double rest_memory_gib,
                                                     std::int64_t state_bytes_per_request,
                                                     double mamba_full_memory_ratio,
                                                     std::int64_t draft_tokens,
                                                     std::int64_t mamba_ratio);
// Recurrent slots per running request under the extra_buffer strategy: 1
// without the radix cache; else the max-running-requests ratio (3) plus the
// ping-pong track buffer (2 under overlap scheduling, 1 without).
[[nodiscard]] std::int64_t default_mamba_ratio(bool radix_cache, bool overlap_schedule);
// kv_cache_configurator: token slots left for full-attention KV once the
// speculative scratch and the recurrent pool are carved out.
[[nodiscard]] std::int64_t default_kv_token_budget(const KvTokenBudgetInputs& inputs);

}  // namespace qvac_grid
