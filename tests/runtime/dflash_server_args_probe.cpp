#include "qvac_grid/entrypoints/dflash_server_args.h"
#include "qvac_grid/entrypoints/speculative_server_args.h"
#include "qvac_grid/entrypoints/http_json.h"
#include <algorithm>
#include <iostream>

using namespace qvac_grid;
json::Value ring_checks(const json::Value& input) {
  const auto& a = input.at("args");
  DFlashDraftRingContext context;
  context.disaggregation_mode = a.at("disaggregation_mode").string();
  context.disaggregation_transfer_backend = a.at("disaggregation_transfer_backend").string();
  context.disaggregation_decode_host_receive_threshold = a.at("disaggregation_decode_host_receive_threshold").number();
  context.enable_unified_memory = a.at("enable_unified_memory").boolean();
  context.dcp_size = a.at("dcp_size").integer();
  std::int64_t loads = 0, policies = 0;
  auto load = [&] {
    ++loads;
    if (input.at("load_error").boolean()) throw std::runtime_error("fixture load failure");
    return input.at("config");
  };
  context.draft_attention_dcp_size = [&](const json::Value& config, std::int64_t size) {
    ++policies;
    if (http_json::serialize_json(config) != http_json::serialize_json(input.at("config")) || size != context.dcp_size)
      throw std::runtime_error("ring did not borrow the loaded config and requested DCP width");
    if (input.at("policy_error").boolean()) throw std::runtime_error("fixture policy failure");
    return input.at("effective_dcp").integer();
  };
  json::Value::Object result;
  try {
    const auto& backend = a.at("draft_backend");
    if (input.at("integrated").boolean()) {
      ServerArgs args;
      args.speculative_algorithm = "DFLASH";
      args.speculative_draft_model_path = "draft";
      args.speculative_num_draft_tokens = 16;
      args.speculative_draft_attention_backend = backend.string();
      DFlashResolutionContext c;
      c.device = "cuda";
      c.platform_name = "TestPlatform";
      c.fallback_backend = "flashinfer";
      c.load_draft_config = load;
      c.ring_context = context;
      if (!input.at("ring_switch").is_null()) c.draft_kv_ring_switch = input.at("ring_switch").boolean();
      resolve_dflash_server_args(args, c);
      result["enabled"] = json::Value(args.speculative_dflash_draft_kv_ring);
    } else {
      const auto reason = draft_kv_ring_unsupported_reason(load,
          backend.is_null() ? std::nullopt : std::optional(backend.string()), context);
      result["reason"] = reason ? json::Value(*reason) : json::Value{};
    }
  } catch (const std::exception& e) { result["error"] = json::Value(std::string(e.what())); }
  result["loads"] = json::Value(loads);
  result["policies"] = json::Value(policies);
  return json::Value(std::move(result));
}
json::Value common_checks(const json::Value& input) {
  const auto& a = input.at("args");
  ServerArgs args;
  args.speculative_algorithm = a.at("speculative_algorithm").is_null()
      ? "" : a.at("speculative_algorithm").string();
  args.speculative_use_block_verification = a.at("speculative_use_block_verification").boolean();
  args.speculative_use_rejection_sampling = a.at("speculative_use_rejection_sampling").boolean();
  for (auto [key, dest] : {std::pair{"speculative_draft_window_size", &args.speculative_draft_window_size},
                          std::pair{"speculative_draft_sink_size", &args.speculative_draft_sink_size}})
    if (!a.at(key).is_null()) *dest = a.at(key).integer();
  SpeculativeValidationContext context;
  context.device = a.at("device").string();
  context.disaggregation_decode = a.at("disaggregation_mode").string() == "decode";
  context.disaggregation_decode_enable_radix_cache = a.at("disaggregation_decode_enable_radix_cache").boolean();
  context.dp_spec_prefill_coordination = input.at("coordination").boolean();
  context.enable_multi_layer_eagle = a.at("enable_multi_layer_eagle").boolean();
  json::Value::Array warnings;
  context.warning = [&](const std::string& text) { warnings.emplace_back(text); };
  json::Value::Object result;
  try { validate_speculative_server_args(args, context); }
  catch (const std::exception& e) { result["error"] = json::Value(std::string(e.what())); }
  const auto wire = serialize_server_args(args);
  if (serialize_server_args(deserialize_server_args(wire)) != wire)
    throw std::runtime_error("common speculative flags changed during rank transport");
  result["warnings"] = json::Value(std::move(warnings));
  result["rejection_sampling"] = json::Value(args.speculative_use_rejection_sampling);
  return json::Value(std::move(result));
}
int main() {
  for (std::string line; std::getline(std::cin, line);) {
    auto result = json::Value::Object{};
    std::int64_t loads = 0, ring_calls = 0, warnings = 0;
    try {
      const auto input = json::parse(line);
      if (input.object().contains("ring")) {
        std::cout << http_json::serialize_json(ring_checks(input)) << '\n';
        continue;
      }
      if (input.object().contains("common")) {
        std::cout << http_json::serialize_json(common_checks(input)) << '\n';
        continue;
      }
      if (input.object().contains("draft_kv_dtype")) {
        // CLI -> rank transport -> draft KV dtype admission.
        std::vector<std::string> words{"probe", "--model-path", "target", "--artifacts", "target"};
        for (const auto& word : input.at("cli").array()) words.push_back(word.string());
        std::vector<char*> argv;
        for (auto& word : words) argv.push_back(word.data());
        json::Value::Object out;
        try {
          auto args = deserialize_server_args(serialize_server_args(
              parse_server_args(static_cast<int>(argv.size()), argv.data())));
          out["dtype"] = json::Value(std::string(resolve_dflash_draft_kv_cache_dtype(args, input.at("config"))));
          out["ok"] = json::Value(true);
        } catch (const std::exception& e) { out["error"] = json::Value(std::string(e.what())); }
        std::cout << http_json::serialize_json(json::Value(std::move(out))) << '\n';
        continue;
      }
      const auto& a = input.at("args");
      const auto& p = input.at("platform");
      ServerArgs args;
      const bool cli = input.object().contains("cli");
      if (cli) {
        std::vector<std::string> words{"probe", "--model-path", "target", "--artifacts", "target"};
        for (const auto& word : input.at("cli").array()) words.push_back(word.string());
        std::vector<char*> argv;
        for (auto& word : words) argv.push_back(word.data());
        args = parse_server_args(static_cast<int>(argv.size()), argv.data());
        // The rank receives the parsed configuration, including presence.
        args = deserialize_server_args(serialize_server_args(args));
        args.max_running_requests_unresolved = !args.max_running_requests_explicit;
      } else {
        args.speculative_draft_model_path = a.at("speculative_draft_model_path").is_null()
            ? "" : a.at("speculative_draft_model_path").string();
        if (!a.at("speculative_draft_model_path").is_null())
          args.explicit_server_options.push_back("--speculative-draft-model-path");
        args.pp_size = a.at("pp_size").integer();
        auto number = [&](const char* key, std::int64_t& dest) {
          if (!a.at(key).is_null()) {
            dest = a.at(key).integer();
            std::string flag = key;
            std::replace(flag.begin(), flag.end(), '_', '-');
            args.explicit_server_options.push_back("--" + flag);
          }
        };
        number("speculative_num_steps", args.speculative_num_steps);
        number("speculative_eagle_topk", args.speculative_eagle_topk);
        number("speculative_num_draft_tokens", args.speculative_num_draft_tokens);
        for (auto [key, dest] : {std::pair{"speculative_dflash_block_size", &args.speculative_dflash_block_size},
                                std::pair{"speculative_draft_window_size", &args.speculative_draft_window_size}})
          if (!a.at(key).is_null()) *dest = a.at(key).integer();
        if (!a.at("speculative_draft_attention_backend").is_null()) {
          args.speculative_draft_attention_backend = a.at("speculative_draft_attention_backend").string();
          args.explicit_server_options.push_back("--speculative-draft-attention-backend");
        }
        args.speculative_dflash_draft_kv_ring = a.at("speculative_dflash_draft_kv_ring").boolean();
        args.max_running_requests_unresolved = a.at("max_running_requests").is_null();
        if (!args.max_running_requests_unresolved) args.max_running_requests = a.at("max_running_requests").integer();
      }
      DFlashResolutionContext c;
      c.device = a.at("device").string();
      c.platform_name = "TestPlatform";
      c.out_of_tree = p.at("out_of_tree").boolean();
      c.supports_algorithm = p.at("supports_algorithm").boolean();
      c.attn_dp_enabled = a.at("enable_dp_attention").boolean();
      c.enable_dp_lm_head = a.at("enable_dp_lm_head").boolean();
      c.attn_cp_size = a.at("attn_cp_size").integer();
      c.dp_spec_prefill_coordination = input.at("coordination").boolean();
      if (!a.at("prefill_attention_backend").is_null()) c.target_prefill_backend = a.at("prefill_attention_backend").string();
      if (!p.at("fallback").is_null()) c.fallback_backend = p.at("fallback").string();
      if (p.at("sm100").boolean()) c.noncausal_mha_fallback_backend = "fa4";
      c.supports_draft_backend = [&](const std::string& name) {
        const auto& names = p.at("supported").array();
        return std::any_of(names.begin(), names.end(), [&](const auto& n) { return n.string() == name; });
      };
      c.load_draft_config = [&] {
        ++loads;
        if (input.at("load_error").boolean()) throw std::runtime_error("fixture load failure");
        return input.at("config");
      };
      if (!input.at("ring_switch").is_null()) c.draft_kv_ring_switch = input.at("ring_switch").boolean();
      c.ring_unsupported_reason = [&](const std::string&) -> std::optional<std::string> {
        ++ring_calls;
        if (input.at("ring_reason").is_null()) return std::nullopt;
        return input.at("ring_reason").string();
      };
      c.warning = [&](const std::string&) { ++warnings; };
      if (cli) {
        SpeculativeValidationContext common;
        common.device = c.device;
        common.dp_spec_prefill_coordination = c.dp_spec_prefill_coordination;
        common.warning = c.warning;
        validate_speculative_server_args(args, common);
      }
      resolve_dflash_server_args(args, c);
      const auto wire = serialize_server_args(args);
      if (serialize_server_args(deserialize_server_args(wire)) != wire)
        throw std::runtime_error("DFlash launch values changed during rank transport");
      auto disabled = args;
      disabled.speculative_algorithm.clear();
      const auto off = resolved_server_args(disabled);
      if (off.object().contains("speculative_dflash_block_size") ||
          off.object().contains("speculative_draft_window_size") ||
          off.object().contains("speculative_draft_attention_backend") ||
          off.object().contains("speculative_dflash_draft_kv_ring"))
        throw std::runtime_error("internal DFlash fields leaked into feature-off server_info");
      auto enabled = args;
      enabled.speculative_algorithm = "DFLASH";
      if (resolved_server_args(enabled).at("speculative_dflash_draft_kv_ring").boolean() !=
          args.speculative_dflash_draft_kv_ring)
        throw std::runtime_error("resolved DFlash fields missing from server_info");
      result["values"] = json::Value(json::Value::Object{
        {"speculative_num_steps", json::Value(std::int64_t(args.speculative_num_steps))},
        {"speculative_eagle_topk", json::Value(std::int64_t(args.speculative_eagle_topk))},
        {"speculative_num_draft_tokens", json::Value(std::int64_t(args.speculative_num_draft_tokens))},
        {"speculative_draft_attention_backend", json::Value(args.speculative_draft_attention_backend)},
        {"speculative_dflash_draft_kv_ring", json::Value(args.speculative_dflash_draft_kv_ring)},
        {"max_running_requests", json::Value(std::int64_t(args.max_running_requests))}});
    } catch (const std::exception& e) { result["error"] = json::Value(std::string(e.what())); }
    result["loads"] = json::Value(loads);
    result["ring_calls"] = json::Value(ring_calls);
    result["warnings"] = json::Value(warnings);
    std::cout << http_json::serialize_json(json::Value(std::move(result))) << '\n';
  }
}
