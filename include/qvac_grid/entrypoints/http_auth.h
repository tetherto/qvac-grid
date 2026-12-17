#pragma once

#include <string_view>

namespace qvac_grid {
// Route auth metadata and the pure middleware decision.
enum class AuthLevel { Normal, AdminOptional, AdminForce };
struct AuthDecision {
  bool allowed;
  int error_status_code = 401;
};
[[nodiscard]] AuthDecision decide_request_auth(
    std::string_view method, std::string_view path,
    std::string_view authorization_header, std::string_view api_key,
    std::string_view admin_api_key, AuthLevel auth_level);
// Only a full method/path match inherits an endpoint's metadata, as in
// Starlette routing. Unsupported routes and wrong methods remain Normal.
[[nodiscard]] AuthLevel request_auth_level(std::string_view method,
                                          std::string_view path);
} // namespace qvac_grid
