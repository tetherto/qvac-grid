// HiCache storage HTTP endpoints: clear, attach, detach and status, the
// missing admin API key response, and the config view updates.
#include "qvac_grid/entrypoints/serving_hicache_storage.h"

#include "qvac_grid/entrypoints/http_json.h"
#include "qvac_grid/utils/json.h"

namespace qvac_grid {

namespace {
constexpr std::string_view kRoute = "/hicache/storage-backend";
constexpr std::string_view kClearRoute = "/hicache/storage-backend/clear";
constexpr std::string_view kText = "text/plain; charset=utf-8";
constexpr std::string_view kJson = "application/json";

HiCacheStorageHttpResult admin_api_key_missing() {
  return {400,
          "{\"error\":\"This endpoint requires admin API key, but this server was started without "
          "one (admin-api-key). Restart with --admin-api-key to enable.\"}",
          std::string(kJson)};
}

json::Value optional_value(const std::optional<std::string>& value) {
  return value ? json::Value(*value) : json::Value();
}

// AttachHiCacheStorageReqInput: hicache_storage_backend (str) plus three
// optional strings; other keys are ignored.
std::optional<AttachHiCacheStorageReqInput> parse_attach(std::string_view body, std::string& error) {
  try {
    const auto value = json::parse(std::string(body));
    if (!value.is_object()) {
      error = "the request body must be a JSON object";
      return std::nullopt;
    }
    AttachHiCacheStorageReqInput req;
    const auto& object = value.object();
    const auto backend = object.find("hicache_storage_backend");
    if (backend == object.end() || !backend->second.is_string()) {
      error = "hicache_storage_backend is required and must be a string";
      return std::nullopt;
    }
    req.hicache_storage_backend = backend->second.string();
    const auto optional = [&](const char* key, std::optional<std::string>& field) {
      const auto it = object.find(key);
      if (it == object.end() || it->second.is_null()) return true;
      if (!it->second.is_string()) {
        error = std::string(key) + " must be a string or null";
        return false;
      }
      field = it->second.string();
      return true;
    };
    if (!optional("hicache_storage_backend_extra_config_json", req.hicache_storage_backend_extra_config_json) ||
        !optional("hicache_storage_prefetch_policy", req.hicache_storage_prefetch_policy) ||
        !optional("hicache_write_policy", req.hicache_write_policy))
      return std::nullopt;
    return req;
  } catch (const std::exception& parse_error) {
    error = parse_error.what();
    return std::nullopt;
  }
}
}  // namespace

HiCacheStorageConfigView::HiCacheStorageConfigView(const ServerArgs& args) {
  fields_.hicache_storage_backend = args.hicache_storage_backend;
  fields_.hicache_storage_backend_extra_config = args.hicache_storage_backend_extra_config;
  fields_.hicache_storage_prefetch_policy = args.hicache_storage_prefetch_policy;
  fields_.hicache_write_policy = args.hicache_write_policy;
}

HiCacheStorageConfigView::Fields HiCacheStorageConfigView::get() const {
  std::lock_guard lock(mutex_);
  return fields_;
}

void HiCacheStorageConfigView::record_attach(const AttachHiCacheStorageReqInput& req) {
  std::lock_guard lock(mutex_);
  fields_.hicache_storage_backend = req.hicache_storage_backend;
  if (req.hicache_storage_backend_extra_config_json)
    fields_.hicache_storage_backend_extra_config = req.hicache_storage_backend_extra_config_json;
  if (req.hicache_storage_prefetch_policy)
    fields_.hicache_storage_prefetch_policy = *req.hicache_storage_prefetch_policy;
  if (req.hicache_write_policy) fields_.hicache_write_policy = *req.hicache_write_policy;
}

void HiCacheStorageConfigView::record_detach() {
  std::lock_guard lock(mutex_);
  fields_.hicache_storage_backend.reset();
  fields_.hicache_storage_backend_extra_config.reset();
}

void HiCacheStorageConfigView::publish(ServerArgs& args) const {
  const auto fields = get();
  args.hicache_storage_backend = fields.hicache_storage_backend;
  args.hicache_storage_backend_extra_config = fields.hicache_storage_backend_extra_config;
  args.hicache_storage_prefetch_policy = fields.hicache_storage_prefetch_policy;
  args.hicache_write_policy = fields.hicache_write_policy;
}

bool is_hicache_storage_route(std::string_view path) { return path == kRoute || path == kClearRoute; }

std::string hicache_l3_cache_layout_json(const ServerArgs& published, const HiCacheStorageConfigView& view) {
  const auto backend = published.enable_hierarchical_cache ? view.get().hicache_storage_backend : std::nullopt;
  json::Value::Object layout{
      {"enabled", json::Value(false)},
      {"backend", optional_value(backend)},
      {"page_size", json::Value(static_cast<std::int64_t>(published.page_size))},
      {"hicache_object_layout", json::Value(json::Value::Object{{"pools", json::Value(json::Value::Array{})}})},
      {"reason", json::Value(std::string(published.enable_hierarchical_cache ? "Mooncake storage is not attached"
                                                                             : "Hierarchical cache is disabled"))}};
  return http_json::serialize_json(json::Value(std::move(layout)));
}

std::optional<HiCacheStorageHttpResult> serve_hicache_storage(std::string_view method, std::string_view path,
    std::string_view body, bool admin_api_key_set, GenerationRuntime& runtime,
    HiCacheStorageConfigView& view) {
  if (path == kClearRoute && method == "POST") {
    const auto ret = runtime.hicache_storage({"", ClearHiCacheReqInput{}});
    return HiCacheStorageHttpResult{ret.success ? 200 : 400, "Hierarchical cache storage backend cleared.\n",
                                    std::string(kText)};
  }
  if (path != kRoute) return std::nullopt;
  if (method == "PUT") {
    if (!admin_api_key_set) return admin_api_key_missing();
    std::string error;
    auto req = parse_attach(body, error);
    if (!req) {
      json::Value::Object detail{{"error", json::Value(error)}};
      return HiCacheStorageHttpResult{400, http_json::serialize_json(json::Value(std::move(detail))),
                                      std::string(kJson)};
    }
    const auto ret = runtime.hicache_storage({"", *req});
    // The config view follows a successful fan-out only.
    if (ret.success) view.record_attach(*req);
    return HiCacheStorageHttpResult{
        ret.success ? 200 : 400,
        std::string(ret.success ? "HiCache storage backend attached.\n"
                                : "Failed to attach HiCache storage backend.\n") +
            (ret.message.empty() ? "" : ret.message + "\n"),
        std::string(kText)};
  }
  if (method == "DELETE") {
    if (!admin_api_key_set) return admin_api_key_missing();
    const auto ret = runtime.hicache_storage({"", DetachHiCacheStorageReqInput{}});
    if (ret.success) view.record_detach();
    return HiCacheStorageHttpResult{
        ret.success ? 200 : 400,
        std::string(ret.success ? "HiCache storage backend detached.\n"
                                : "Failed to detach HiCache storage backend.\n") +
            (ret.message.empty() ? "" : ret.message + "\n"),
        std::string(kText)};
  }
  if (method == "GET") {
    if (!admin_api_key_set) return admin_api_key_missing();
    const auto fields = view.get();
    json::Value::Object status{
        {"hicache_storage_backend", optional_value(fields.hicache_storage_backend)},
        {"hicache_storage_backend_extra_config", optional_value(fields.hicache_storage_backend_extra_config)},
        {"hicache_storage_prefetch_policy", json::Value(fields.hicache_storage_prefetch_policy)},
        {"hicache_write_policy", json::Value(fields.hicache_write_policy)}};
    return HiCacheStorageHttpResult{200, http_json::serialize_json(json::Value(std::move(status))),
                                    std::string(kJson)};
  }
  return std::nullopt;
}

}  // namespace qvac_grid
