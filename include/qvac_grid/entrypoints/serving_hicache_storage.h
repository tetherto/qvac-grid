#pragma once
#include "qvac_grid/model_executor/generation_runtime.h"
#include "qvac_grid/entrypoints/server_args.h"

#include <mutex>
#include <optional>
#include <string>
#include <string_view>

namespace qvac_grid {

// Config view of the four HiCache storage fields (updated on a successful
// attach/detach), read by GET /hicache/storage-backend and /server_info.
// Thread-safe.
class HiCacheStorageConfigView {
 public:
  explicit HiCacheStorageConfigView(const ServerArgs& args);
  struct Fields {
    std::optional<std::string> hicache_storage_backend;
    std::optional<std::string> hicache_storage_backend_extra_config;
    std::string hicache_storage_prefetch_policy;
    std::string hicache_write_policy;
  };
  [[nodiscard]] Fields get() const;
  void record_attach(const AttachHiCacheStorageReqInput& req);
  void record_detach();
  // Overlays the current fields on a server-args copy (/server_info).
  void publish(ServerArgs& args) const;

 private:
  mutable std::mutex mutex_;
  Fields fields_;
};

struct HiCacheStorageHttpResult {
  int status = 200;
  std::string body;
  std::string content_type;
};
// PUT/DELETE/GET /hicache/storage-backend and POST
// /hicache/storage-backend/clear. nullopt when the route is not one of them.
[[nodiscard]] std::optional<HiCacheStorageHttpResult> serve_hicache_storage(
    std::string_view method, std::string_view path, std::string_view body, bool admin_api_key_set,
    GenerationRuntime& runtime, HiCacheStorageConfigView& view);
[[nodiscard]] bool is_hicache_storage_route(std::string_view path);
// GET /get_hicache_l3_cache_layout: the external object-key layout exists only
// for the Mooncake store, which is not supported, so every reply is the
// disabled L3 layout. published carries the resolved page size.
[[nodiscard]] std::string hicache_l3_cache_layout_json(const ServerArgs& published,
                                                       const HiCacheStorageConfigView& view);

}  // namespace qvac_grid
