#include "qvac_grid/entrypoints/serving_engine.h"
#include "qvac_grid/entrypoints/http_json.h"
#include <fstream>

namespace qvac_grid {
json::Value scheduler_internal_state(const ServerArgs& args, const LoadSnapshot& load) {
  auto state = resolved_server_args(args).object();
  state["world_size"] = json::Value(static_cast<std::int64_t>(args.tp_size * args.pp_size));
  state["last_gen_throughput"] = json::Value(load.gen_throughput);
  state["effective_max_running_requests_per_dp"] = json::Value(load.max_running_requests);
  const auto mamba_slots = load.mamba_available_tokens + load.mamba_evictable_tokens + load.mamba_used_tokens;
  if (mamba_slots > 0) state["max_mamba_cache_size"] = json::Value(mamba_slots);
  if (!load.decode_cuda_graph_bs.is_null()) state["decode_cuda_graph_bs"] = load.decode_cuda_graph_bs;
  if (!load.prefill_cuda_graph_bs.is_null()) state["prefill_cuda_graph_bs"] = load.prefill_cuda_graph_bs;
  return json::Value(std::move(state));
}

std::string server_info_json(const ServerArgs& args, json::Value internal_states,
                            json::Value scheduler_info) {
  auto info = resolved_server_args(args).object();
  for (const auto& [key, value] : scheduler_info.object()) info[key] = value;
  info["launch_command"] = args.launch_command.empty() ? json::Value() : json::Value(args.launch_command);
  info["startup_time"] = json::Value(); // Native does not yet collect startup phase timings.
  info["internal_states"] = std::move(internal_states);
  info["version"] = json::Value(std::string("qvac-grid"));
  info["model_defaults"] = json::Value(json::Value::Object{
      {"enabled", json::Value(!args.disable_model_defaults)},
      {"applied", args.applied_model_defaults}});
  info["chat_parsers"] = args.chat_parsers;
  info["frontend"] = json::Value(std::string("cpp"));
  info["kv_events"] = json::Value(); // No KV-event publisher is configured.
  return http_json::serialize_json(json::Value(std::move(info)));
}

std::string model_card_json(std::string_view model, std::int64_t context_length,
                            std::int64_t created) {
  return "{\"id\":" + json::quote_string(model) +
      ",\"object\":\"model\",\"created\":" + std::to_string(created) +
      ",\"owned_by\":\"qvac-grid\",\"root\":" + json::quote_string(model) +
      ",\"parent\":null,\"max_model_len\":" + std::to_string(context_length) + '}';
}

std::string model_info_json(const ServerArgs& args) {
  using namespace http_json;
  std::ifstream input(args.model_path / "config.json");
  if (!input) throw std::runtime_error("cannot read checkpoint config.json");
  const auto config = json::parse(std::string(std::istreambuf_iterator<char>(input), {}));
  const auto field = [&](std::string_view key) {
    const auto found = config.object().find(key);
    return found == config.object().end() ? "null" : serialize_json(found->second);
  };
  const auto nullable = [](std::string_view value) {
    return value.empty() ? "null" : json::quote_string(value);
  };
  // Only generation models are served. Capability fields describe the
  // checkpoint rather than frontend support.
  const auto present = [&](std::string_view key) {
    const auto found = config.object().find(key);
    return found != config.object().end() && !found->second.is_null();
  };
  const bool language_only = args.language_model_only ||
      (present("language_model_only") && config.at("language_model_only").boolean());
  const bool vision = !language_only && (present("vision_config") ||
      (present("vision_n_layers") && config.at("vision_n_layers").integer() > 0));
  const bool audio = !language_only && (present("audio_config") || present("sound_config") ||
      (present("thinker_config") && config.at("thinker_config").object().contains("audio_config")));
  return "{\"model_path\":" + json::quote_string(args.model_path.string()) +
      ",\"served_model_name\":" + json::quote_string(args.served_model_name.empty()
          ? args.model_path.string() : args.served_model_name) +
      ",\"tokenizer_path\":" + json::quote_string(args.model_path.string()) +
      ",\"is_generation\":true,\"preferred_sampling_params\":null,\"weight_version\":\"default\""
      ",\"load_format\":\"auto\",\"reasoning_parser\":" + nullable(args.reasoning_parser) +
      ",\"tool_call_parser\":" + nullable(args.tool_call_parser) +
      ",\"disaggregation_mode\":\"null\",\"has_image_understanding\":" + (vision ? "true" : "false") +
      ",\"has_audio_understanding\":" + (audio ? "true" : "false") +
      ",\"model_type\":" + field("model_type") + ",\"architectures\":" + field("architectures") + '}';
}

void serve_abort_request(const json::Value& request,
    const std::function<void(std::string_view, bool)>& abort) {
  std::string rid;
  bool all = false;
  if (const auto found = request.object().find("rid");
      found != request.object().end() && !found->second.is_null())
    rid = found->second.string();
  if (const auto found = request.object().find("abort_all"); found != request.object().end())
    all = found->second.boolean();
  if (all || !rid.empty()) abort(rid, all);
}
} // namespace qvac_grid
