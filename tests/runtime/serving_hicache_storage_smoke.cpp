// HiCache storage administration: PUT/DELETE/GET /hicache/storage-backend
// and POST /hicache/storage-backend/clear. Literal status codes and bodies,
// the admin-API-key requirement, body validation before dispatch, the
// tokenizer-side config view (record_config_updates) following successful
// fan-outs only, and GET /get_hicache_l3_cache_layout.
#include "qvac_grid/entrypoints/http_auth.h"
#include "qvac_grid/entrypoints/serving_hicache_storage.h"

#include <iostream>
#include <vector>

namespace {
class Runtime final : public qvac_grid::GenerationRuntime {
 public:
  std::vector<qvac_grid::HiCacheStorageReqInput> requests;
  qvac_grid::HiCacheStorageReqOutput reply{"", true, ""};
  qvac_grid::GenerationResult generate(std::string_view, std::uint32_t,
      qvac_grid::SamplingParameters) override { throw std::runtime_error("unexpected generate"); }
  qvac_grid::RequestId submit_token_ids(qvac_grid::GenerationRequest) override { throw std::runtime_error("unexpected submit"); }
  std::vector<qvac_grid::RequestId> submit_token_ids_batch(std::vector<qvac_grid::GenerationRequest>) override { throw std::runtime_error("unexpected batch submit"); }
  bool cancel(std::string_view) override { throw std::runtime_error("unexpected cancel"); }
  std::optional<qvac_grid::GenerationEvent> wait_event(std::chrono::milliseconds) override { throw std::runtime_error("unexpected event"); }
  qvac_grid::GenerationResult wait(std::string_view) override { throw std::runtime_error("unexpected wait"); }
  std::vector<qvac_grid::GenerationResult> generate_batch(std::vector<qvac_grid::GenerationRequest>) override { throw std::runtime_error("unexpected generate batch"); }
  qvac_grid::HiCacheStorageReqOutput hicache_storage(qvac_grid::HiCacheStorageReqInput req) override {
    requests.push_back(std::move(req));
    return reply;
  }
};
void require(bool ok, const char* what) {
  if (!ok) throw std::runtime_error(what);
}
}  // namespace

int main() {
  try {
    using qvac_grid::serve_hicache_storage;
    Runtime runtime;
    qvac_grid::ServerArgs args;
    args.hicache_storage_prefetch_policy = "timeout";
    args.hicache_write_policy = "write_through";
    qvac_grid::HiCacheStorageConfigView view(args);
    const std::string route = "/hicache/storage-backend";
    // Without --admin-api-key PUT/DELETE/GET refuse before dispatch; clear does not.
    const auto missing = serve_hicache_storage("PUT", route, "{}", false, runtime, view);
    require(missing && missing->status == 400 &&
                missing->body.find("This endpoint requires admin API key") != std::string::npos,
            "missing admin key response differs from T");
    require(serve_hicache_storage("DELETE", route, "", false, runtime, view)->status == 400 &&
                serve_hicache_storage("GET", route, "", false, runtime, view)->status == 400 &&
                runtime.requests.empty(),
            "admin-key gate dispatched");
    const auto cleared = serve_hicache_storage("POST", route + "/clear", "", false, runtime, view);
    require(cleared && cleared->status == 200 && cleared->body == "Hierarchical cache storage backend cleared.\n" &&
                runtime.requests.size() == 1 &&
                std::holds_alternative<qvac_grid::ClearHiCacheReqInput>(runtime.requests.back().request),
            "clear differs from T");
    // A body without the backend is rejected before dispatch.
    require(serve_hicache_storage("PUT", route, "{}", true, runtime, view)->status == 400 &&
                runtime.requests.size() == 1,
            "invalid attach body dispatched");
    // Successful attach: the literal text, then the view follows.
    runtime.reply = {"", true, "Attached HiCache storage backend successfully."};
    const auto attached = serve_hicache_storage("PUT", route,
        R"({"hicache_storage_backend":"file","hicache_storage_backend_extra_config_json":"{}","hicache_write_policy":"write_back","rid":"ignored"})",
        true, runtime, view);
    require(attached && attached->status == 200 &&
                attached->body == "HiCache storage backend attached.\nAttached HiCache storage backend successfully.\n",
            "attach text differs from T");
    const auto& attach = std::get<qvac_grid::AttachHiCacheStorageReqInput>(runtime.requests.back().request);
    require(attach.hicache_storage_backend == "file" && attach.hicache_storage_backend_extra_config_json == "{}" &&
                !attach.hicache_storage_prefetch_policy && attach.hicache_write_policy == "write_back",
            "attach fields differ");
    const auto status = serve_hicache_storage("GET", route, "", true, runtime, view);
    require(status && status->status == 200 &&
                status->body == R"({"hicache_storage_backend":"file","hicache_storage_backend_extra_config":"{}","hicache_storage_prefetch_policy":"timeout","hicache_write_policy":"write_back"})",
            "status view differs");
    // A failed fan-out leaves the view untouched.
    runtime.reply = {"", false, "Reject detach: scheduler is not idle. #queue-req=1 #running-req=0"};
    const auto refused = serve_hicache_storage("DELETE", route, "", true, runtime, view);
    require(refused && refused->status == 400 &&
                refused->body == "Failed to detach HiCache storage backend.\nReject detach: scheduler is not idle. #queue-req=1 #running-req=0\n" &&
                view.get().hicache_storage_backend == "file",
            "failed detach differs from T");
    runtime.reply = {"", true, "Detached HiCache storage backend successfully."};
    require(serve_hicache_storage("DELETE", route, "", true, runtime, view)->status == 200 &&
                !view.get().hicache_storage_backend && !view.get().hicache_storage_backend_extra_config &&
                view.get().hicache_write_policy == "write_back",
            "detach view differs from T");
    // Other methods are not these routes' handlers; ADMIN_OPTIONAL auth.
    require(!serve_hicache_storage("POST", route, "", true, runtime, view) &&
                qvac_grid::request_auth_level("PUT", route) == qvac_grid::AuthLevel::AdminOptional &&
                qvac_grid::request_auth_level("POST", route + "/clear") == qvac_grid::AuthLevel::AdminOptional,
            "route table differs from T");
    // GET /get_hicache_l3_cache_layout: the disabled layout (no Mooncake
    // store).
    qvac_grid::ServerArgs published = args;
    published.page_size = 64;
    require(qvac_grid::hicache_l3_cache_layout_json(published, view) ==
                R"({"backend":null,"enabled":false,"hicache_object_layout":{"pools":[]},"page_size":64,"reason":"Hierarchical cache is disabled"})",
            "disabled-HiCache layout differs from T");
    published.enable_hierarchical_cache = true;
    require(qvac_grid::hicache_l3_cache_layout_json(published, view) ==
                R"({"backend":null,"enabled":false,"hicache_object_layout":{"pools":[]},"page_size":64,"reason":"Mooncake storage is not attached"})",
            "file-backend layout differs from T");
    std::cout << "HiCache storage HTTP administration matches T\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
