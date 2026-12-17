#include "qvac_grid/entrypoints/arg_groups/hicache.h"
#include "qvac_grid/entrypoints/server_args.h"
#include "qvac_grid/utils/json.h"
#include "qvac_grid/entrypoints/http_json.h"
#include <iostream>
#include <type_traits>

using namespace qvac_grid;
template<class T> void read(const json::Value& v, T& out) {
  if constexpr (std::is_same_v<T, bool>) out = v.boolean();
  else if constexpr (std::is_same_v<T, std::string>) out = v.string();
  else if constexpr (std::is_same_v<T, double>) out = v.number();
  else out = v.integer();
}
template<class T> void read(const json::Value& v, std::optional<T>& out) {
  if (v.is_null()) out.reset();
  else { T value; read(v, value); out = std::move(value); }
}
template<class T> json::Value value(const T& v) { return json::Value(v); }
template<class T> json::Value value(const std::optional<T>& v) {
  return v ? value(*v) : json::Value();
}
int main() {
  for (std::string line; std::getline(std::cin, line);) {
    const auto input = json::parse(line);
    const auto& fields = input.at("fields").object();
    ServerArgs a;
    HiCacheResolutionContext c;
#define READ(owner, name) if (auto it = fields.find(#name); it != fields.end()) read(it->second, owner.name)
    READ(a, enable_hierarchical_cache);
    READ(a, hicache_host_memory_mode); READ(a, hicache_ratio); READ(a, hicache_size);
    READ(a, hicache_host_memory_fraction); READ(a, hicache_write_policy);
    READ(a, hicache_io_backend); READ(a, hicache_mem_layout); READ(a, hicache_storage_backend);
    READ(a, hicache_storage_prefetch_policy); READ(a, hicache_storage_backend_extra_config);
    READ(a, hicache_storage_prefetch_retry_poll_interval); READ(a, hicache_storage_prefetch_retry_max_attempts);
    READ(a, hicache_storage_key_scheme); READ(a, hicache_storage_head_partition);
    READ(a, hicache_storage_layer_partition);
    READ(c, disaggregation_mode); READ(c, disaggregation_decode_enable_offload_kvcache);
    READ(c, disaggregation_decode_retraction_backup); READ(c, disaggregation_decode_host_receive_threshold);
    READ(c, dcp_size); READ(c, speculative_algorithm); READ(c, enable_lmcache); READ(c, enable_hisparse);
    READ(c, enable_unified_memory); READ(c, use_mla_backend);
#undef READ
    a = deserialize_server_args(serialize_server_args(a));
    std::string error, message;
    try {
      auto phase = input.at("phase").string();
      if (phase != "active") handle_hicache_ratio_default(a, c);
      if (phase != "ratio") handle_hicache(a, c);
    } catch (const HiCacheUnsupported& e) { error = "NotImplementedError"; message = e.what(); }
      catch (const std::invalid_argument& e) { error = "ValueError"; message = e.what(); }
    a = deserialize_server_args(serialize_server_args(a));
    json::Value::Object output;
#define WRITE(name) output[#name] = value(a.name)
    WRITE(enable_hierarchical_cache);
    WRITE(hicache_host_memory_mode); WRITE(hicache_ratio); WRITE(hicache_size);
    WRITE(hicache_host_memory_fraction); WRITE(hicache_write_policy);
    WRITE(hicache_io_backend); WRITE(hicache_mem_layout); WRITE(hicache_storage_backend);
    WRITE(hicache_storage_prefetch_policy); WRITE(hicache_storage_backend_extra_config);
    WRITE(hicache_storage_prefetch_retry_poll_interval); WRITE(hicache_storage_prefetch_retry_max_attempts);
    WRITE(hicache_storage_key_scheme); WRITE(hicache_storage_head_partition);
    WRITE(hicache_storage_layer_partition);
#undef WRITE
    std::cout << http_json::serialize_json(json::Value(json::Value::Object{
        {"fields", json::Value(std::move(output))}, {"error", value(error)}, {"message", value(message)}})) << '\n';
  }
}
