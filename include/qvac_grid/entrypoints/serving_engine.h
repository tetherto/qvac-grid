#pragma once
#include "qvac_grid/utils/json.h"
#include "qvac_grid/entrypoints/server_args.h"
#include "qvac_grid/managers/load_snapshot.h"
#include <functional>

namespace qvac_grid {
// Native handlers for http_server.model_info and http_server.abort_request.
[[nodiscard]] std::string model_info_json(const ServerArgs& args);
[[nodiscard]] json::Value scheduler_internal_state(const ServerArgs& args,
                                                  const LoadSnapshot& load);
[[nodiscard]] std::string server_info_json(const ServerArgs& args,
    json::Value internal_states, json::Value scheduler_info = json::Value(json::Value::Object{}));
[[nodiscard]] std::string model_card_json(std::string_view model,
    std::int64_t context_length, std::int64_t created);
void serve_abort_request(const json::Value& request,
                        const std::function<void(std::string_view, bool)>& abort);
} // namespace qvac_grid
