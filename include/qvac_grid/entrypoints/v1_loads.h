#pragma once
#include "qvac_grid/managers/load_snapshot.h"
#include <optional>
#include <span>

namespace qvac_grid {
class GenerationRuntime;
struct ServerArgs;
struct LoadsResponse {
  int status = 200;
  std::string body, content_type = "application/json";
};
// The /v1/loads route. /get_load is the native compatibility alias.
[[nodiscard]] LoadsResponse get_loads_response(std::span<const LoadSnapshot> loads,
    std::size_t num_accelerators, std::optional<std::int64_t> dp_rank = {},
    std::string_view include = {}, std::string_view format = {});
[[nodiscard]] LoadsResponse serve_get_loads(const GenerationRuntime& runtime,
    const ServerArgs& args, std::string_view query);
} // namespace qvac_grid
