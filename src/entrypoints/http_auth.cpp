#include "qvac_grid/entrypoints/http_auth.h"
#include "qvac_grid/common/constant_time.h"

namespace qvac_grid {
namespace {
bool bearer_matches(std::string_view header, std::string_view expected) {
  const auto space = header.find(' ');
  if (space != 6) return false;
  constexpr std::string_view bearer = "bearer";
  for (std::size_t i = 0; i < bearer.size(); ++i) {
    auto c = header[i];
    if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
    if (c != bearer[i]) return false;
  }
  const auto token = header.substr(space + 1);
  return constant_time_equal(token, expected);
}
} // namespace
AuthDecision decide_request_auth(std::string_view method, std::string_view path,
    std::string_view authorization, std::string_view api_key,
    std::string_view admin_api_key, AuthLevel level) {
  if (method == "OPTIONS" || path.starts_with("/health") ||
      path.starts_with("/ready") || path.starts_with("/metrics")) return {true};
  if (level == AuthLevel::AdminForce) {
    if (admin_api_key.empty()) return {false, 403};
    return {bearer_matches(authorization, admin_api_key)};
  }
  if (level == AuthLevel::AdminOptional) {
    const auto key = admin_api_key.empty() ? api_key : admin_api_key;
    return {key.empty() || bearer_matches(authorization, key)};
  }
  return {api_key.empty() || bearer_matches(authorization, api_key)};
}
AuthLevel request_auth_level(std::string_view method, std::string_view path) {
  if ((path == "/flush_cache" && (method == "GET" || method == "POST")) ||
      (path == "/abort_request" && method == "POST") ||
      ((path == "/add_external_corpus" || path == "/remove_external_corpus") && method == "POST") ||
      (path == "/list_external_corpora" && method == "GET") ||
      // HiCache storage administration.
      path == "/hicache/storage-backend" || path == "/hicache/storage-backend/clear")
    return AuthLevel::AdminOptional;
  return AuthLevel::Normal;
}
} // namespace qvac_grid
