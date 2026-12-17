#include "qvac_grid/speculative/dflash_utils.h"
#include "qvac_grid/model_executor/spec_aux_hidden_state.h"

#include <iomanip>
#include <iostream>
#include <sstream>

namespace {
using qvac_grid::json::Value;
void write(const Value& v) {
  if (v.is_null()) std::cout << "null";
  else if (v.is_boolean()) std::cout << (v.boolean() ? "true" : "false");
  else if (v.is_integer_literal()) std::cout << v.integer_literal();
  else if (v.is_number()) {
    if (std::isnan(v.number())) std::cout << "NaN";
    else if (std::isinf(v.number())) std::cout << (v.number() < 0 ? "-Infinity" : "Infinity");
    else std::cout << std::setprecision(17) << v.number();
  } else if (v.is_string()) std::cout << qvac_grid::json::quote_string(v.string());
  else if (v.is_array()) {
    std::cout << '[';
    bool first = true;
    for (const auto& item : v.array()) { if (!first) std::cout << ','; first = false; write(item); }
    std::cout << ']';
  } else {
    std::cout << '{';
    bool first = true;
    for (const auto& [key, item] : v.object()) {
      if (!first) std::cout << ',';
      first = false; std::cout << qvac_grid::json::quote_string(key) << ':'; write(item);
    }
    std::cout << '}';
  }
}
Value value(const std::vector<std::int64_t>& values) {
  Value::Array a;
  for (auto v : values) a.emplace_back(v);
  return Value(std::move(a));
}
template <class T> Value value(const T& v) { return Value(v); }
template <class T> Value value(const std::optional<T>& v) { return v ? value(*v) : Value{}; }
}

int main() {
  for (std::string line; std::getline(std::cin, line);) {
    try {
      const auto request = qvac_grid::json::parse(line);
      const auto& config = request.at("config");
      const auto& op = request.at("op").string();
      if (op == "aux") {
        std::int64_t loads = 0, warnings = 0;
        Value::Object result;
        try {
          const auto aux = qvac_grid::resolve_dflash_aux_hidden_state(
              request.at("enabled").boolean(), request.at("is_draft").boolean(), [&] {
                ++loads;
                return qvac_grid::parse_dflash_draft_config(config);
              }, request.at("target").is_null() ? std::nullopt : std::optional(request.at("target").integer()),
              request.at("loops").integer(), [&](const std::string&) { ++warnings; });
          result["enabled"] = value(aux.dflash_use_aux_hidden_state);
          result["draft_layers"] = value(aux.dflash_draft_num_layers);
          result["kv_layers"] = value(aux.draft_kv_num_layers);
          result["ids"] = value(aux.dflash_target_layer_ids);
        } catch (const std::exception& e) { result["error"] = Value(std::string(e.what())); }
        result["loads"] = value(loads);
        result["warnings"] = value(warnings);
        write(Value(std::move(result)));
      } else if (op == "layer_types") {
        const auto types = qvac_grid::get_dflash_layer_types(config);
        write(types ? Value(*types) : Value{});
      } else if (op == "window") {
        write(value(qvac_grid::get_dflash_attention_sliding_window_size(
            config, request.at("checkpoint_window").boolean())));
      } else if (op == "mla") {
        qvac_grid::validate_dflash_mla_draft_config(config);
        write(Value(true));
      } else {
        const auto c = qvac_grid::parse_dflash_draft_config(config);
        if (op == "require") write(value(c.require_num_layers()));
        else if (op == "block") {
          const auto& fallback = request.at("default");
          write(value(c.resolve_block_size(fallback.is_null() ? std::nullopt : std::optional(fallback.integer()))));
        } else if (op == "layers") {
          const auto& draft = request.at("draft");
          write(value(c.resolve_target_layer_ids(request.at("target").integer(),
              draft.is_null() ? std::nullopt : std::optional(draft.integer()))));
        } else {
          Value::Object result;
#define FIELD(name) result.emplace(#name, value(c.name))
          FIELD(num_hidden_layers); FIELD(num_target_layers); FIELD(block_size);
          FIELD(conv_kernel_size); FIELD(conv_group_size); FIELD(selector_rank); FIELD(selector_top_k);
          FIELD(output_multiplier); FIELD(final_logit_softcapping); FIELD(target_layer_ids);
          FIELD(mask_token); FIELD(mask_token_id); FIELD(projector_type); FIELD(shift_label);
          FIELD(pure_draft_prefix_len); FIELD(gru_hidden_dim); FIELD(emb_dim);
          FIELD(attention_sink_bias); FIELD(attention_value_scale); FIELD(is_mla);
#undef FIELD
          write(Value(std::move(result)));
        }
      }
    } catch (const std::exception& e) {
      write(Value(Value::Object{{"error", Value(std::string(e.what()))}}));
    }
    std::cout << '\n';
  }
}
