#pragma once

// AttachHiCacheStorageReqInput, DetachHiCacheStorageReqInput,
// ClearHiCacheReqInput and their (success, message) outputs, which the
// tokenizer fans out to every scheduler (PUT/DELETE /hicache/storage-backend,
// POST /hicache/storage-backend/clear).

#include <optional>
#include <string>
#include <variant>

namespace qvac_grid {

struct AttachHiCacheStorageReqInput {
  std::string hicache_storage_backend;
  std::optional<std::string> hicache_storage_backend_extra_config_json;
  std::optional<std::string> hicache_storage_prefetch_policy;
  std::optional<std::string> hicache_write_policy;
  bool operator==(const AttachHiCacheStorageReqInput&) const = default;
};
struct DetachHiCacheStorageReqInput {
  bool operator==(const DetachHiCacheStorageReqInput&) const = default;
};
struct ClearHiCacheReqInput {
  bool operator==(const ClearHiCacheReqInput&) const = default;
};

// C++ envelope for the typed scheduler control transport (a control input,
// applied by every rank in step order; each attention shard's leader replies
// and the frontend merges the replies).
struct HiCacheStorageReqInput {
  std::string request_id;
  std::variant<AttachHiCacheStorageReqInput, DetachHiCacheStorageReqInput, ClearHiCacheReqInput> request;
  bool operator==(const HiCacheStorageReqInput&) const = default;
};
// The reply to an attach, detach or clear request.
struct HiCacheStorageReqOutput {
  std::string request_id;
  bool success = false;
  std::string message;
  bool operator==(const HiCacheStorageReqOutput&) const = default;
};

}  // namespace qvac_grid
