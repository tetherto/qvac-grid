#include "qvac_grid/entrypoints/arg_groups/hicache.h"
#include <utility>

namespace qvac_grid {

void handle_hicache_ratio_default(HiCacheArguments& a, const HiCacheResolutionContext& c) {
  if (a.hicache_host_memory_fraction &&
      !(0 < *a.hicache_host_memory_fraction && *a.hicache_host_memory_fraction <= 1))
    throw std::invalid_argument("--hicache-host-memory-fraction must be in (0, 1].");
  // Check the requested ratio before publishing its default: an inferred
  // ratio keeps automatic sizing enabled, an explicit ratio disables it.
  const bool explicit_size = a.hicache_ratio.has_value() || a.hicache_size > 0;
  if (!a.hicache_ratio && c.disaggregation_mode != "decode")
    a.hicache_ratio = a.hicache_host_memory_mode == "buffer_only" ? 1.2 : 2.0;
  if (explicit_size) a.hicache_host_memory_fraction.reset();
}

void validate_hicache_host_memory_mode(HiCacheArguments& a, const HiCacheResolutionContext& c) {
  if (a.hicache_host_memory_mode != "cache" && a.hicache_host_memory_mode != "buffer_only")
    throw std::invalid_argument("hicache_host_memory_mode must be 'cache' or 'buffer_only', got '" +
        a.hicache_host_memory_mode + "'");
  if (a.hicache_size <= 0 && !a.hicache_ratio && c.disaggregation_mode != "decode")
    throw std::invalid_argument("--hicache-host-memory-mode " + a.hicache_host_memory_mode +
        " requires a host pool size: pass --hicache-size or --hicache-ratio.");
  if (a.hicache_host_memory_mode == "cache") return;
  if (!a.hicache_storage_backend)
    throw std::invalid_argument("--hicache-host-memory-mode buffer_only requires a storage backend "
        "(--hicache-storage-backend): host memory is only a staging buffer and all cached data lives in storage.");
  if (a.hicache_write_policy == "write_back") a.hicache_write_policy = "write_through";
  if (c.disaggregation_mode == "decode")
    throw std::invalid_argument("--hicache-host-memory-mode buffer_only is not supported on "
        "decode instances: the decode-side prefetch and offload paths bypass the buffer-mode "
        "pipeline, fetching without its prefix context and never consuming its staged holds. "
        "Prefill instances share the standard scheduler path and are supported.");
}

void resolve_hicache_key_scheme(HiCacheArguments& a, const HiCacheResolutionContext& c) {
  if (a.hicache_storage_key_scheme != "unified") {
    if (a.hicache_mem_layout == "page_unified" && a.hicache_storage_backend)
      throw std::invalid_argument("--hicache-mem-layout page_unified with storage requires "
          "--hicache-storage-key-scheme unified to distinguish its byte order.");
    if (a.hicache_storage_head_partition || a.hicache_storage_layer_partition)
      throw std::invalid_argument("--hicache-storage-head-partition / --hicache-storage-layer-partition "
          "require --hicache-storage-key-scheme unified.");
    return;
  }
  for (auto [name, value] : {
      std::pair{"--hicache-storage-head-partition", a.hicache_storage_head_partition},
      std::pair{"--hicache-storage-layer-partition", a.hicache_storage_layer_partition}})
    if (value && *value <= 0)
      throw std::invalid_argument(std::string(name) + " must be positive, got " + std::to_string(*value) + ".");
  if (!a.hicache_storage_backend)
    throw std::invalid_argument("--hicache-storage-key-scheme unified names L3 objects, so it needs "
        "--hicache-storage-backend.");
  if (*a.hicache_storage_backend != "file")
    throw HiCacheUnsupported("--hicache-storage-key-scheme unified supports only the file backend; got '" +
        *a.hicache_storage_backend + "'.");
  if (c.speculative_algorithm)
    throw HiCacheUnsupported("--hicache-storage-key-scheme unified does not support speculative "
        "decoding: the draft layers are not part of the L3 layer grid.");
  if (c.dcp_size > 1)
    throw HiCacheUnsupported("--hicache-storage-key-scheme unified does not support decode "
        "context parallelism (--dcp-size > 1): a DCP rank holds sub-page slices, which need token-granule storage keys.");
  a.hicache_mem_layout = "page_unified";
  a.hicache_io_backend = "kernel";
}

void resolve_layout_io_compatibility(HiCacheArguments& a) {
  if (a.hicache_mem_layout == "page_unified") {
    if (a.hicache_io_backend != "kernel")
      throw std::invalid_argument("--hicache-mem-layout page_unified requires --hicache-io-backend kernel: "
          "the direct backend copies a page block verbatim and cannot produce this byte order.");
    return;
  }
  if (a.hicache_mem_layout == "page_first_direct" && a.hicache_io_backend == "kernel")
    a.hicache_io_backend = "direct";
  if (a.hicache_mem_layout == "page_first" && a.hicache_io_backend == "direct")
    a.hicache_mem_layout = "page_first_direct";
}

void resolve_storage_layout_compatibility(HiCacheArguments& a, const HiCacheResolutionContext& c) {
  if (a.hicache_storage_backend == "mooncake" && c.dcp_size > 1) return;
  if ((a.hicache_storage_backend != "mooncake" && a.hicache_storage_backend != "npu_memcache") ||
      a.hicache_mem_layout != "layer_first") return;
  if (a.hicache_io_backend == "direct") a.hicache_mem_layout = "page_first_direct";
  else if (a.hicache_io_backend == "kernel") a.hicache_mem_layout = "page_first";
}

void resolve_unified_memory_layout_io(HiCacheArguments& a, const HiCacheResolutionContext& c) {
  if (c.enable_unified_memory && a.hicache_mem_layout == "page_first_direct") {
    a.hicache_mem_layout = "page_first";
    a.hicache_io_backend = "kernel";
  }
}

void resolve_hicache_dcp_compatibility(const HiCacheArguments& a, const HiCacheResolutionContext& c) {
  if (c.dcp_size <= 1 || !a.enable_hierarchical_cache) return;
  if (a.hicache_storage_backend && a.hicache_host_memory_mode == "buffer_only")
    throw HiCacheUnsupported("HiCache L3 with DCP does not support buffer_only host memory.");
  if (c.speculative_algorithm && *c.speculative_algorithm != "DSPARK" && *c.speculative_algorithm != "DFLASH")
    throw HiCacheUnsupported("HiCache with --dcp-size > 1 only supports DSPARK and DFLASH speculative decoding.");
  if (c.enable_lmcache)
    throw HiCacheUnsupported("--enable-lmcache with --dcp-size > 1 is not supported: LMCache has no DCP-aware index translation.");
  if (c.enable_hisparse)
    throw HiCacheUnsupported("--enable-hisparse with --dcp-size > 1 is not supported: the HiSparse host pool is constructed without DCP translation.");
  if (!c.use_mla_backend)
    throw HiCacheUnsupported("HiCache with --dcp-size > 1 is only supported for MLA models: "
        "the index translation lives in MLATokenToKVPoolHost, and the MHA host pool has none.");
}

void handle_hicache(HiCacheArguments& a, const HiCacheResolutionContext& c) {
  if (!(a.enable_hierarchical_cache || c.disaggregation_decode_enable_offload_kvcache ||
        (c.disaggregation_mode == "decode" && (!c.disaggregation_decode_retraction_backup ||
            *c.disaggregation_decode_retraction_backup == "host_pool")))) return;
  validate_hicache_host_memory_mode(a, c);
  if (c.disaggregation_decode_host_receive_threshold < 1) a.hicache_mem_layout = "layer_first";
  resolve_hicache_key_scheme(a, c);
  resolve_layout_io_compatibility(a);
  resolve_storage_layout_compatibility(a, c);
  resolve_unified_memory_layout_io(a, c);
  if (c.disaggregation_decode_host_receive_threshold < 1 && a.hicache_mem_layout != "layer_first")
    throw std::invalid_argument("The resolved HiCache storage layout '" + a.hicache_mem_layout +
        "' cannot share the layer_first decode host pool used by KV transfer");
  resolve_hicache_dcp_compatibility(a, c);
}

}  // namespace qvac_grid
