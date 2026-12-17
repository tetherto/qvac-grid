#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

#include "qvac_grid/model_executor/executable_model.h"
#include "qvac_grid/mem_cache/mamba_radix_cache_strategy.h"
#include "qvac_grid/mem_cache/request_to_token_pool.h"
#include "qvac_grid/mem_cache/mamba_state_pool.h"
#include "qvac_grid/mem_cache/paged_attention_kv_pool.h"

namespace qvac_grid {

class NcclGroup;

struct KvCacheConfiguratorOptions {
  ModelMemoryLayout layout;
  std::int64_t context_length = 0;
  std::int64_t page_size = 1;
  double mem_fraction_static = 0.0;
  bool multimodal = false;
  std::int64_t omitted_resident_bytes = 0;

  // User constraints. Zero means automatic sizing. Request and recurrent-state
  // limits are server-wide; each attention-DP worker sizes its own pools
  // from limit // attn_dp_size.
  std::int64_t max_total_tokens = 0;
  std::size_t max_running_requests = 0;
  std::int64_t max_mamba_cache_size = 0;
  std::int64_t attn_dp_size = 1;
  double mamba_full_memory_ratio = 0.9;

  bool radix_cache = true;
  bool overlap_schedule = true;
  MambaCacheStrategy mamba_strategy = MambaCacheStrategy::ExtraBuffer;

  // EAGLE/STANDALONE draft KV uses explicit draft layer descriptors when
  // the physical draft dtype/layout differs; otherwise it is the target
  // attention cell scaled by this layer count.
  // Draft-token intermediate recurrent state is charged in the joint solve.
  std::int64_t eagle_draft_layers = 0;
  std::int64_t speculative_num_draft_tokens = 0;
  // The speculative recurrent scratch holds one row per request, rounded up
  // to this multiple (the verify graphs' request alignment under attention DP).
  std::int64_t speculative_verify_row_alignment = 1;
  // Positional scratch can direct padded writes to a separate discard row.
  bool speculative_verify_discard_row = false;
  // layout.replayssm_spec_cache_len > 0 (--enable-linear-replayssm-spec,
  // GDN): no per-step SSM scratch is reserved; the request-scoped ring is
  // fixed bytes for max(1, max_running_requests // attn_dp_size) + 1 rows
  // (replayssm_ring_memory_charge).
  // layout.speculative_verify_tuples (the lossless tuple verify): each verify
  // row is charged its real scratch (compute_verify_tuple_bytes_per_request)
  // instead of a full state per draft token; the automatic slot solve spends
  // the difference on slots while they cap the running requests.
};

struct KvCacheMemoryProfile {
  std::int64_t pre_model_load_available_bytes = 0;
  std::int64_t available_bytes = 0;
};

struct KvCacheConfiguration {
  std::int64_t max_total_tokens = 0;
  std::size_t max_running_requests = 0;
  std::int64_t max_mamba_cache_size = 0;

  std::int64_t kv_cell_bytes = 0;
  std::int64_t recurrent_slot_bytes = 0;
  std::int64_t speculative_scratch_bytes = 0;
  std::int64_t replayssm_ring_bytes = 0;
  std::int64_t profiled_token_capacity = 0;
  std::int64_t available_pool_bytes = 0;
  std::int64_t mamba_ratio = 1;
};

// Resolved pool construction, separate from the memory-capacity solve. Typed
// model configurators use this boundary too; draft workers borrow target rows.
struct MemoryPoolBuildConfig {
  at::Device device = at::kCPU;
  std::int64_t max_running_requests = 0;
  std::int64_t context_length = 0;
  std::int64_t max_total_tokens = 0;
  std::int64_t recurrent_slots = 0;
  ModelMemoryLayout layout;
  std::shared_ptr<RequestToTokenPool> request_pool;
  std::optional<KDAStateDescriptor> kda_state;
  std::int64_t kda_layers = 0;
};
struct MemoryPools {
  std::shared_ptr<RequestToTokenPool> requests;
  std::shared_ptr<PagedAttentionKvPool> paged;
  std::shared_ptr<DSATokenToKVPool> dsa;
  std::shared_ptr<MambaStatePool> recurrent;
};

// The KV cache configurator, including the default pool configurator.  It
// turns model-provided layer descriptors and a measured memory profile into
// the shared request, recurrent and KV pool capacities.  It has no model-name
// branches.
class KVCacheConfigurator final {
 public:
  explicit KVCacheConfigurator(KvCacheConfiguratorOptions options);

  [[nodiscard]] KvCacheConfiguration configure(
      const KvCacheMemoryProfile& profile) const;

  [[nodiscard]] static MemoryPools configure(const MemoryPoolBuildConfig& config);

  [[nodiscard]] static std::int64_t compute_cell_size(
      const ModelMemoryLayout& layout, std::int64_t eagle_draft_layers = 0);
  [[nodiscard]] static std::int64_t compute_recurrent_slot_size(
      const ModelMemoryLayout& layout);
  // ReplaySSM ring bytes per request for GDN: compact d/k, fp32 g and, for a
  // 16-bit ring, the d/k low parts, over every layer.
  [[nodiscard]] static std::int64_t compute_replayssm_ring_bytes_per_request(
      const ModelMemoryLayout& layout);
  // spec_intermediate_bytes_per_req under the lossless tuple verify
  // (layout.speculative_verify_tuples): one request row's verify scratch as
  // the recurrent pool allocates it, the deduplicated convolution windows
  // (width x (draft_tokens + length - 1)) and the FP32 (u, k, g) tuples
  // (heads x (value + key + 1) x draft_tokens), over every recurrent layer.
  [[nodiscard]] static std::int64_t compute_verify_tuple_bytes_per_request(
      const ModelMemoryLayout& layout, std::int64_t draft_tokens);
  [[nodiscard]] static std::int64_t calculate_mamba_ratio(
      bool radix_cache, bool overlap_schedule, MambaCacheStrategy strategy);

  // get_available_gpu_memory(distributed=True): empty the CUDA allocator's
  // unused blocks, measure every local device, then MIN-reduce the result
  // across the runner's rank group.
  [[nodiscard]] static std::int64_t minimum_available_bytes(
      std::span<const int> devices, const std::shared_ptr<NcclGroup>& group);

 private:
  KvCacheConfiguratorOptions options_;
};

}  // namespace qvac_grid
