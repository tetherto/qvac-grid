#include "qvac_grid/entrypoints/http_auth.h"
#include "qvac_grid/utils/json.h"
#include <iostream>

int main() {
  try {
    std::string line;
    while (std::getline(std::cin, line)) {
      const auto row = qvac_grid::json::parse(line);
      const auto text = [&](const char* key) -> std::string_view {
        const auto& value = row.at(key);
        return value.is_null() ? std::string_view{} : value.string();
      };
      const auto method = text("method"), path = text("path");
      auto level = qvac_grid::request_auth_level(method, path);
      if (const auto it = row.object().find("level"); it != row.object().end()) {
        const auto name = it->second.string();
        if (name == "admin_force") level = qvac_grid::AuthLevel::AdminForce;
        else if (name == "admin_optional") level = qvac_grid::AuthLevel::AdminOptional;
        else if (name == "normal") level = qvac_grid::AuthLevel::Normal;
        else throw std::invalid_argument("unknown auth level");
      }
      const auto decision = qvac_grid::decide_request_auth(method, path,
          text("authorization_header"), text("api_key"), text("admin_api_key"), level);
      std::cout << "{\"allowed\":" << (decision.allowed ? "true" : "false")
                << ",\"error_status_code\":" << decision.error_status_code << "}\n";
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n'; return 1;
  }
}
