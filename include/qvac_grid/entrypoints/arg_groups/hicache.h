#pragma once

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>

namespace qvac_grid {

// Parsed by the shared CLI, resolved once by the launcher and transported
// intact to the existing rank cache startup.
struct HiCacheArguments {
  bool enable_hierarchical_cache = false;
  std::string hicache_host_memory_mode = "cache";
  std::optional<double> hicache_ratio;
  std::int64_t hicache_size = 0;
  std::optional<double> hicache_host_memory_fraction = 0.8;
  std::string hicache_write_policy = "write_through";
  std::string hicache_io_backend = "kernel";
  std::string hicache_mem_layout = "page_first";
  std::optional<std::string> hicache_storage_backend;
  std::string hicache_storage_prefetch_policy = "timeout";
  std::optional<std::string> hicache_storage_backend_extra_config;
  std::int64_t hicache_storage_prefetch_retry_poll_interval = 8;
  std::int64_t hicache_storage_prefetch_retry_max_attempts = 8;
  std::string hicache_storage_key_scheme = "rank-suffix";
  std::optional<std::int64_t> hicache_storage_head_partition;
  std::optional<std::int64_t> hicache_storage_layer_partition;
};

// Resolved values borrowed from the other argument groups. No model identity
// enters the shared hook; the adapter supplies use_mla_backend.
struct HiCacheResolutionContext {
  std::string disaggregation_mode = "null";
  bool disaggregation_decode_enable_offload_kvcache = false;
  std::optional<std::string> disaggregation_decode_retraction_backup;
  double disaggregation_decode_host_receive_threshold = 1.0;
  std::int64_t dcp_size = 1;
  std::optional<std::string> speculative_algorithm;
  bool enable_lmcache = false, enable_hisparse = false;
  bool enable_unified_memory = false, use_mla_backend = false;
};

// Unsupported, as opposed to invalid, settings, so callers can tell them apart.
class HiCacheUnsupported : public std::logic_error {
 public:
  using std::logic_error::logic_error;
};

void handle_hicache_ratio_default(HiCacheArguments&, const HiCacheResolutionContext&);
void validate_hicache_host_memory_mode(HiCacheArguments&, const HiCacheResolutionContext&);
void resolve_hicache_key_scheme(HiCacheArguments&, const HiCacheResolutionContext&);
void resolve_layout_io_compatibility(HiCacheArguments&);
void resolve_storage_layout_compatibility(HiCacheArguments&, const HiCacheResolutionContext&);
void resolve_unified_memory_layout_io(HiCacheArguments&, const HiCacheResolutionContext&);
void resolve_hicache_dcp_compatibility(const HiCacheArguments&, const HiCacheResolutionContext&);
// The HiCache/offload part of HiCache resolution. The separate external-linker
// feature's config parsing/validation is not included. Ratio defaulting is an
// earlier hook, intentionally not repeated here.
void handle_hicache(HiCacheArguments&, const HiCacheResolutionContext&);

}  // namespace qvac_grid
