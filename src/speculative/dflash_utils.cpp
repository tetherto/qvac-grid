#include "qvac_grid/speculative/dflash_utils.h"

#include <cmath>
#include <algorithm>
#include <cctype>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>

namespace qvac_grid {

std::vector<std::int64_t> build_target_layer_ids(
    int num_target_layers, int num_draft_layers) {
  if (num_target_layers <= 0) {
    throw std::invalid_argument("num_target_layers must be positive, got " +
                                std::to_string(num_target_layers) + ".");
  }
  if (num_draft_layers <= 0) {
    throw std::invalid_argument("num_draft_layers must be positive, got " +
                                std::to_string(num_draft_layers) + ".");
  }
  if (num_draft_layers == 1) return {num_target_layers / 2};
  constexpr std::int64_t start = 1;
  const std::int64_t end = num_target_layers - 3;
  if (end < start) {
    throw std::invalid_argument(
        "DFlash layer selection requires num_target_layers >= 4. "
        "Got num_target_layers=" + std::to_string(num_target_layers) + ".");
  }
  std::vector<std::int64_t> result;
  result.reserve(num_draft_layers);
  const auto span = end - start;
  for (std::int64_t i = 0; i < num_draft_layers; ++i) {
    // Python round uses ties-to-even. std::round uses ties-away-from-zero;
    // nearbyint depends on the caller's floating-point rounding mode.
    // Both counts are int, so the integer product fits in int64_t.
    const double position = start +
        static_cast<double>(i * span) / (num_draft_layers - 1);
    const auto lower = static_cast<std::int64_t>(std::floor(position));
    const double fraction = position - static_cast<double>(lower);
    result.push_back(lower + (fraction > 0.5 ||
                             (fraction == 0.5 && (lower % 2) != 0)));
  }
  return result;
}

namespace {
using Value = json::Value;

Value cfg_get(const Value& value, std::string_view key, Value fallback = {}) {
  if (!value.is_object()) return fallback;
  const auto it = value.object().find(key);
  return it == value.object().end() ? fallback : it->second;
}

bool truth(const Value& v) {
  if (v.is_null()) return false;
  if (v.is_boolean()) return v.boolean();
  if (v.is_number()) return v.number() != 0;
  if (v.is_string()) return !v.string().empty();
  return v.is_array() ? !v.array().empty() : !v.object().empty();
}

std::string repr(const Value& v) {
  if (v.is_null()) return "None";
  if (v.is_boolean()) return v.boolean() ? "True" : "False";
  if (v.is_integer_literal()) return v.integer_literal();
  if (v.is_number()) return std::to_string(v.number());
  if (v.is_string()) return "'" + v.string() + "'";
  std::string result = v.is_array() ? "[" : "{";
  auto append = [&](const std::string& s) {
    if (result.size() > 1) result += ", ";
    result += s;
  };
  if (v.is_array()) for (const auto& item : v.array()) append(repr(item));
  else for (const auto& [key, item] : v.object()) append("'" + key + "': " + repr(item));
  return result + (v.is_array() ? "]" : "}");
}

std::string type_name(const Value& v) {
  if (v.is_null()) return "NoneType";
  if (v.is_boolean()) return "bool";
  if (v.is_integer_literal()) return "int";
  if (v.is_number()) return "float";
  if (v.is_string()) return "str";
  return v.is_array() ? "list" : "dict";
}

// Checkpoint numeric coercion follows int()/float(), including bool and
// truncated floats. Fixed-width overflow is rejected before any cast.
std::string numeric_text(const Value& v) {
  if (!v.is_string()) throw std::invalid_argument("expected numeric value");
  const auto& raw = v.string();
  auto begin = raw.find_first_not_of(" \t\r\n\v\f");
  if (begin == std::string::npos) throw std::invalid_argument("empty numeric value");
  auto s = raw.substr(begin, raw.find_last_not_of(" \t\r\n\v\f") - begin + 1);
  for (std::size_t i = 0; i < s.size(); ++i)
    if (s[i] == '_' && (i == 0 || i + 1 == s.size() ||
        !std::isdigit(static_cast<unsigned char>(s[i-1])) ||
        !std::isdigit(static_cast<unsigned char>(s[i+1]))))
      throw std::invalid_argument("invalid numeric separator");
  s.erase(std::remove(s.begin(), s.end(), '_'), s.end());
  return s;
}

std::int64_t as_int(const Value& v) {
  if (v.is_boolean()) return v.boolean();
  if (v.is_integer_literal()) return v.integer();
  if (v.is_number()) {
    const double n = std::trunc(v.number());
    if (!std::isfinite(n) || n < -9223372036854775808.0 || n >= 9223372036854775808.0)
      throw std::out_of_range("DFLASH config integer exceeds int64");
    return static_cast<std::int64_t>(n);
  }
  const auto s = numeric_text(v);
  const auto begin = (s[0] == '+' || s[0] == '-') ? 1U : 0U;
  if (begin == s.size() || !std::all_of(s.begin()+begin, s.end(),
      [](unsigned char c) { return c >= '0' && c <= '9'; }))
    throw std::invalid_argument("invalid integer");
  return std::stoll(s);
}

double as_float(const Value& v) {
  if (v.is_boolean()) return v.boolean();
  if (v.is_number()) return v.number();
  const auto s = numeric_text(v);
  // Python float does not accept C hexadecimal floats.
  if (s.find_first_of("xXpP()") != std::string::npos)
    throw std::invalid_argument("invalid float");
  char* end = nullptr;
  const double n = std::strtod(s.c_str(), &end);
  if (end == s.c_str() || end != s.c_str()+s.size())
    throw std::invalid_argument("invalid float");
  return n;
}

std::optional<std::int64_t> optional_int(const Value& v, const std::string& field,
                                        std::int64_t minimum) {
  if (v.is_null()) return std::nullopt;
  std::int64_t n;
  try { n = as_int(v); }
  catch (const std::exception&) { throw std::invalid_argument("Invalid " + field + "=" + repr(v) + "."); }
  if (n < minimum)
    throw std::invalid_argument(field + " must be " +
        (minimum == 1 ? "positive" : ">= " + std::to_string(minimum)) +
        ", got " + std::to_string(n) + ".");
  return n;
}

std::string optional_repr(std::optional<std::int64_t> v) {
  return v ? std::to_string(*v) : "None";
}

Value dflash_config(const Value& config) {
  const auto v = cfg_get(config, "dflash_config");
  if (v.is_object()) return v;
  // A sequence of key/value pairs is accepted as a dictionary; failed
  // conversion returns an empty dictionary. Non-string scalar keys cannot match
  // the named config fields, but do not invalidate other entries.
  Value::Object object;
  if (v.is_array()) {
    for (const auto& pair : v.array()) {
      if (pair.is_string() && pair.string().size() == 2) {
        object.insert_or_assign(pair.string().substr(0, 1), Value(pair.string().substr(1)));
      } else {
        if (!pair.is_array() || pair.array().size() != 2 || pair.array()[0].is_array() || pair.array()[0].is_object())
          return Value(Value::Object{});
        if (pair.array()[0].is_string())
          object.insert_or_assign(pair.array()[0].string(), pair.array()[1]);
      }
    }
  }
  return Value(std::move(object));
}

bool parse_is_mla(const Value& config, std::optional<std::int64_t> layers) {
  if (config.object().contains("attention_mode") && config.object().contains("attention_modes"))
    throw std::invalid_argument("DFLASH dflash_config sets both attention_mode and attention_modes; set only one.");
  auto raw = cfg_get(config, "attention_modes");
  if (raw.is_null()) raw = Value(Value::Array{cfg_get(config, "attention_mode", Value(std::string("gqa")))});
  else if (!raw.is_array() || !layers || raw.array().size() != static_cast<std::uint64_t>(*layers))
    throw std::invalid_argument("DFLASH dflash_config.attention_modes must list one mode per draft layer (num_hidden_layers=" + optional_repr(layers) + "), got " + repr(raw) + ".");
  std::set<std::string> modes;
  for (const auto& v : raw.array()) {
    auto mode = v.is_string() ? v.string() : repr(v);
    std::transform(mode.begin(), mode.end(), mode.begin(), [](unsigned char c) { return std::tolower(c); });
    modes.insert(mode);
  }
  Value::Array unsupported;
  for (const auto& mode : modes)
    if (mode != "gqa" && mode != "mha" && mode != "mla") unsupported.emplace_back(mode);
  if (!unsupported.empty())
    throw std::invalid_argument("DFLASH draft attention mode(s) " + repr(Value(unsupported)) + " are not supported; expected one of ['gqa', 'mha', 'mla'].");
  if (!modes.contains("mla")) return false;
  if (modes.size() != 1)
    throw std::invalid_argument("DFLASH drafts that mix mla with gqa/mha layers are not supported, got attention modes " + repr(raw) + ".");
  return true;
}
}  // namespace

bool DFlashDraftConfig::is_domino() const {
  return projector_type.is_string() && projector_type.string() == "domino";
}

std::int64_t DFlashDraftConfig::require_num_layers() const {
  if (!num_hidden_layers)
    throw std::invalid_argument("DFLASH requires draft num_hidden_layers in config. Got config without num_hidden_layers.");
  return *num_hidden_layers;
}

std::optional<std::int64_t> DFlashDraftConfig::resolve_block_size(
    std::optional<std::int64_t> default_value) const {
  return block_size ? block_size : default_value;
}

std::vector<std::int64_t> DFlashDraftConfig::resolve_target_layer_ids(
    std::int64_t target_num_layers, std::optional<std::int64_t> draft_num_layers) const {
  if (target_num_layers <= 0)
    throw std::invalid_argument("target_num_layers must be positive, got " + std::to_string(target_num_layers) + ".");
  if (!target_layer_ids) {
    const auto draft = draft_num_layers ? *draft_num_layers : require_num_layers();
    if (target_num_layers > std::numeric_limits<int>::max() ||
        draft > std::numeric_limits<int>::max() || draft < std::numeric_limits<int>::min())
      throw std::out_of_range("DFLASH layer count exceeds native int range");
    return build_target_layer_ids(static_cast<int>(target_num_layers), static_cast<int>(draft));
  }
  if (target_layer_ids->empty())
    throw std::invalid_argument("DFLASH dflash_config.target_layer_ids must be non-empty. Got len(target_layer_ids)=0.");
  for (std::size_t i = 0; i < target_layer_ids->size(); ++i) {
    const auto v = (*target_layer_ids)[i];
    if (v < 0 || v >= target_num_layers)
      throw std::invalid_argument("DFLASH target_layer_ids contains an out-of-range layer id. target_layer_ids[" + std::to_string(i) + "]=" + std::to_string(v) + ", target_num_layers=" + std::to_string(target_num_layers) + ".");
  }
  return *target_layer_ids;
}

std::string dflash_config_repr(const json::Value& value) { return repr(value); }

std::optional<Value::Array> get_dflash_layer_types(const Value& config) {
  const auto text = cfg_get(config, "text_config", config);
  const auto types = cfg_get(text, "layer_types", cfg_get(config, "layer_types"));
  if (types.is_null()) return std::nullopt;
  if (!types.is_array())
    throw std::invalid_argument("DFLASH config.layer_types must be a sequence of attention type strings.");
  return types.array();
}

std::optional<std::int64_t> get_dflash_attention_sliding_window_size(
    const Value& config, bool uses_checkpoint_swa_window) {
  const auto types = get_dflash_layer_types(config);
  if (!types || std::none_of(types->begin(), types->end(), [](const Value& v) {
        return v.is_string() && v.string() == "sliding_attention";
      })) return std::nullopt;
  const auto text = cfg_get(config, "text_config", config);
  auto window = cfg_get(text, "sliding_window", cfg_get(config, "sliding_window"));
  if (window.is_null() && uses_checkpoint_swa_window)
    window = cfg_get(dflash_config(config), "swa_window_size");
  if (window.is_null())
    throw std::invalid_argument("DFLASH sliding_attention layers require config.sliding_window.");
  const auto size = as_int(window);
  if (size == std::numeric_limits<std::int64_t>::min())
    throw std::out_of_range("DFLASH sliding window exceeds int64");
  // Positivity is intentionally not validated here. This is window_left, not
  // the compact draft-cache window configured by the worker.
  return size - 1;
}

void validate_dflash_mla_draft_config(const Value& config) {
  const auto text = cfg_get(config, "text_config", config);
  Value::Array missing;
  for (const auto* key : {"kv_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim"})
    if (cfg_get(text, key).is_null()) missing.emplace_back(std::string(key));
  if (!missing.empty()) throw std::invalid_argument("DFLASH mla draft config is missing " + repr(Value(missing)) + ".");
  if (truth(cfg_get(text, "attention_bias")))
    throw std::invalid_argument("DFLASH mla drafts do not support attention_bias.");
  auto rope = cfg_get(text, "rope_parameters");
  if (!truth(rope)) rope = cfg_get(text, "rope_scaling");
  if (!truth(rope)) rope = Value(Value::Object{});
  if (!rope.is_object()) throw std::invalid_argument("DFLASH mla rope parameters must be a mapping");
  const auto type = cfg_get(rope, "rope_type", cfg_get(rope, "type", Value(std::string("default"))));
  if (!type.is_string() || (type.string() != "default" && type.string() != "yarn" && type.string() != "deepseek_yarn"))
    throw std::invalid_argument("DFLASH mla drafts support rope_type in ['deepseek_yarn', 'default', 'yarn'], got " + repr(type) + ".");
}

DFlashDraftConfig parse_dflash_draft_config(const Value& config) {
  const auto cfg = dflash_config(config);
  const auto text = cfg_get(config, "text_config", config);
  const auto get = [&](std::string_view key) { return cfg_get(cfg, key, cfg_get(config, key)); };
  DFlashDraftConfig out;
  out.num_hidden_layers = optional_int(cfg_get(text, "num_hidden_layers"), "DFLASH draft num_hidden_layers", 1);
  out.num_target_layers = optional_int(get("num_target_layers"), "DFLASH draft num_target_layers", 1);
  out.block_size = optional_int(get("block_size"), "DFLASH block_size", 1);
  const auto zero = Value(std::int64_t{0});
  out.conv_kernel_size = optional_int(cfg_get(cfg, "conv_kernel_size", zero), "DFLASH conv_kernel_size", 0);
  out.conv_group_size = optional_int(cfg_get(cfg, "conv_group_size", zero), "DFLASH conv_group_size", 0);
  if (bool(out.conv_kernel_size.value_or(0)) != bool(out.conv_group_size.value_or(0)))
    throw std::invalid_argument("DFLASH grouped convolution needs conv_kernel_size and conv_group_size together. Got conv_kernel_size=" + optional_repr(out.conv_kernel_size) + ", conv_group_size=" + optional_repr(out.conv_group_size) + ".");
  out.selector_rank = optional_int(cfg_get(cfg, "selector_rank", zero), "DFLASH selector rank", 0);
  out.selector_top_k = optional_int(cfg_get(cfg, "selector_top_k", zero), "DFLASH selector top_k", 0);
  if (bool(out.selector_rank.value_or(0)) != bool(out.selector_top_k.value_or(0)))
    throw std::invalid_argument("DFLASH selector needs rank and top_k together. Got rank=" + optional_repr(out.selector_rank) + ", top_k=" + optional_repr(out.selector_top_k) + ".");
  out.output_multiplier = as_float(cfg_get(cfg, "output_multiplier", Value(1.0)));
  if (out.output_multiplier <= 0) throw std::invalid_argument("DFLASH output_multiplier must be positive.");
  const auto softcap_raw = cfg_get(cfg, "final_logit_softcapping");
  const auto softcap = truth(softcap_raw) ? as_float(softcap_raw) : 0.0;
  if (softcap > 0) out.final_logit_softcapping = softcap;
  const auto ids = get("target_layer_ids");
  if (!ids.is_null()) {
    if (!ids.is_array()) throw std::invalid_argument("DFLASH dflash_config.target_layer_ids must be a list of ints, got type=" + type_name(ids) + ".");
    out.target_layer_ids.emplace();
    for (const auto& id : ids.array()) out.target_layer_ids->push_back(as_int(id));
    if (out.target_layer_ids->empty()) throw std::invalid_argument("DFLASH dflash_config.target_layer_ids must be non-empty. Got len(target_layer_ids)=0.");
  }
  const auto mask = get("mask_token");
  if (!mask.is_null()) {
    if (!mask.is_string() || mask.string().empty())
      throw std::invalid_argument("DFLASH dflash_config.mask_token must be a non-empty string, got " + repr(mask) + ".");
    out.mask_token = mask.string();
  }
  const auto mask_id = get("mask_token_id");
  if (!mask_id.is_null()) {
    if (!mask_id.is_integer_literal())
      throw std::invalid_argument("DFLASH dflash_config.mask_token_id must be an integer, got " + repr(mask_id) + " (type=" + type_name(mask_id) + ").");
    out.mask_token_id = as_int(mask_id);
    if (*out.mask_token_id < 0) throw std::invalid_argument("DFLASH dflash_config.mask_token_id must be non-negative, got " + std::to_string(*out.mask_token_id) + ".");
  }
  const auto sink = cfg_get(cfg, "attention_sink_bias", Value(false));
  if (!sink.is_boolean()) throw std::invalid_argument("DFLASH dflash_config.attention_sink_bias must be a bool, got " + repr(sink) + " (type=" + type_name(sink) + ").");
  out.attention_sink_bias = sink.boolean();
  const auto scale = cfg_get(cfg, "attention_value_scale");
  if (!scale.is_null()) {
    if (!scale.is_number()) throw std::invalid_argument("DFLASH dflash_config.attention_value_scale must be int|float|None, got " + repr(scale) + " (type=" + type_name(scale) + ").");
    out.attention_value_scale = scale.number();
  }
  out.is_mla = parse_is_mla(cfg, out.num_hidden_layers);
  if (out.is_mla && (out.attention_sink_bias || out.attention_value_scale))
    throw std::invalid_argument("DFLASH mla drafts support neither attention_sink_bias nor attention_value_scale.");
  out.projector_type = get("projector_type");
  if (out.is_domino()) {
    const auto shift = get("shift_label");
    out.pure_draft_prefix_len = optional_int(get("pure_draft_prefix_len"), "DFLASH Domino pure_draft_prefix_len", 0);
    out.gru_hidden_dim = optional_int(get("gru_hidden_dim"), "DFLASH Domino gru_hidden_dim", 1);
    const auto nested = optional_int(cfg_get(cfg, "emb_dim"), "DFLASH Domino dflash_config.emb_dim", 1);
    const auto top = optional_int(cfg_get(config, "emb_dim"), "DFLASH Domino top-level emb_dim", 1);
    if (nested && top && nested != top) throw std::invalid_argument("DFLASH Domino emb_dim differs between dflash_config and the top-level config: " + optional_repr(nested) + " != " + optional_repr(top) + ".");
    out.emb_dim = nested ? nested : top;
    if (!shift.is_boolean()) throw std::invalid_argument("DFLASH Domino requires dflash_config.shift_label to be a bool, got " + repr(shift) + ".");
    out.shift_label = shift.boolean();
    if (out.pure_draft_prefix_len != 1) throw std::invalid_argument("DFLASH Domino currently requires pure_draft_prefix_len=1, got " + optional_repr(out.pure_draft_prefix_len) + ".");
    if (!out.gru_hidden_dim) throw std::invalid_argument("DFLASH Domino requires dflash_config.gru_hidden_dim.");
    if (!out.emb_dim) throw std::invalid_argument("DFLASH Domino requires dflash_config.emb_dim.");
    if (out.block_size && *out.block_size <= 1) throw std::invalid_argument("DFLASH Domino requires block_size > 1, got " + optional_repr(out.block_size) + ".");
  }
  return out;
}

}  // namespace qvac_grid
