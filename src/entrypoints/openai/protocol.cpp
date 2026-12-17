#include "protocol.h"
#include "qvac_grid/sampling/stop_regex.h"

namespace qvac_grid::http {


std::string ids_json(const std::vector<std::uint32_t> &ids) {
  std::string output = "[";
  for (std::size_t i = 0; i < ids.size(); ++i) {
    if (i)
      output += ',';
    output += std::to_string(ids[i]);
  }
  return output + ']';
}
std::string number_json(double value) {
  if (!std::isfinite(value))
    return "null";
  char buffer[64];
  const auto [end, error] =
      std::to_chars(buffer, buffer + sizeof(buffer), value);
  if (error != std::errc{})
    throw std::runtime_error("Could not serialize floating-point value");
  return std::string(buffer, end);
}
// The supported byte-level BPE tokenizer already returns original bytes; only
// the token display string is lossy.
std::string bytes_json(std::string_view raw) {
  const std::string_view value = raw;
  std::string output = "[";
  for (std::size_t index = 0; index < value.size(); ++index) {
    if (index)
      output.push_back(',');
    output += std::to_string(static_cast<unsigned char>(value[index]));
  }
  return output + ']';
}
std::string schema_type(const qvac_grid::json::Value &schema) {
  if (!schema.is_object())
    return "string";
  const auto &object = schema.object();
  if (const auto *type = optional(object, "type")) {
    if (type->is_string())
      return type->string();
    if (type->is_array()) {
      for (const auto &candidate : type->array())
        if (candidate.is_string() && candidate.string() != "null")
          return candidate.string();
      return "string";
    }
  }
  for (const std::string_view keyword : {"anyOf", "oneOf"}) {
    if (const auto *branches = optional(object, keyword)) {
      std::vector<std::string> types;
      for (const auto &branch : branches->array())
        types.push_back(schema_type(branch));
      if (!types.empty()) {
        if (std::all_of(types.begin(), types.end(), [&](const auto &value) {
              return value == types.front();
            }))
          return types.front();
        const auto non_null =
            std::find_if(types.begin(), types.end(),
                         [](const auto &value) { return value != "null"; });
        if (types.size() == 2 && non_null != types.end() &&
            std::find(types.begin(), types.end(), "null") != types.end())
          return *non_null;
        if (std::find(types.begin(), types.end(), "string") != types.end())
          return "string";
        return types.front();
      }
    }
  }
  if (const auto *values = optional(object, "enum")) {
    std::string inferred;
    for (const auto &value : values->array()) {
      std::string current =
          value.is_null()      ? "null"
          : value.is_boolean() ? "boolean"
          : value.is_string()  ? "string"
          : value.is_array()   ? "array"
          : value.is_object()  ? "object"
          : std::floor(value.number()) == value.number() ? "integer"
                                                         : "number";
      if (inferred.empty())
        inferred = std::move(current);
      else if (inferred != current)
        return "string";
    }
    return inferred.empty() ? "string" : inferred;
  }
  if (const auto *branches = optional(object, "allOf"))
    for (const auto &branch : branches->array()) {
      const std::string inferred = schema_type(branch);
      if (inferred != "string")
        return inferred;
    }
  if (optional(object, "properties"))
    return "object";
  if (optional(object, "items"))
    return "array";
  return "string";
}

void collect_schema_properties(
    const qvac_grid::json::Value &schema,
    std::map<std::string, std::string, std::less<>> &properties) {
  if (!schema.is_object())
    return;
  const auto &object = schema.object();
  if (const auto *direct = optional(object, "properties")) {
    for (const auto &[name, parameter_schema] : direct->object())
      properties.try_emplace(name, schema_type(parameter_schema));
    return;
  }
  for (const std::string_view keyword : {"anyOf", "oneOf", "allOf"})
    if (const auto *branches = optional(object, keyword))
      for (const auto &branch : branches->array())
        collect_schema_properties(branch, properties);
}

std::vector<qvac_grid::FunctionTool>
parse_function_tools(const qvac_grid::json::Value &value,
                     std::string_view raw_request) {
  std::vector<qvac_grid::FunctionTool> tools;
  const auto raw_tools = raw_json_member(raw_request, "tools");
  if (!raw_tools)
    throw std::invalid_argument("tools are missing from the request");
  const auto raw_items = raw_json_array(*raw_tools);
  if (raw_items.size() != value.array().size())
    throw std::invalid_argument("Tool JSON count mismatch");
  for (std::size_t index = 0; index < value.array().size(); ++index) {
    const auto &tool_value = value.array()[index];
    const auto &tool = tool_value.object();
    const auto *type = optional(tool, "type");
    if (type != nullptr && type->string() != "function")
      throw std::invalid_argument("only function tools are supported");
    const auto &function = tool.at("function").object();
    qvac_grid::FunctionTool parsed;
    parsed.name = function.at("name").string();
    if (const auto *strict = optional(function, "strict"); strict && !strict->is_null())
      parsed.strict = strict->boolean();
    if (parsed.name.empty() ||
        parsed.name.find_first_of("<>\r\n") != std::string::npos)
      throw std::invalid_argument("tool function name is invalid");
    // The function keeps the client's key order, gains missing declared
    // defaults, and omits unset strict/defer_loading.
    const auto *description = optional(function, "description");
    if (description && !description->is_null() && !description->is_string())
      throw std::invalid_argument("tool function description must be a string");
    const auto raw_function = raw_json_member(raw_items[index], "function");
    if (!raw_function)
      throw std::invalid_argument("Tool function JSON is missing");
    const auto *defer = optional(function, "defer_loading");
    if (!defer || defer->is_null()) defer = optional(tool, "defer_loading");
    std::vector<std::string> keys;
    for (const auto &member :
         qvac_grid::detail::PythonJsonRoundTrip::object_members(*raw_function))
      keys.push_back(member.key);
    for (const char *key : {"description", "name", "parameters", "strict", "defer_loading"})
      if (std::find(keys.begin(), keys.end(), key) == keys.end()) keys.emplace_back(key);
    std::string function_dump = "{";
    bool first = true;
    for (const auto &key : keys) {
      std::string value;
      if (key == "strict") {
        if (!parsed.strict) continue;
        value = *parsed.strict ? "true" : "false";
      } else if (key == "defer_loading") {
        if (!defer || defer->is_null()) continue;
        value = serialize_json(*defer, true);
      } else if (key == "description" || key == "name" || key == "parameters") {
        value = std::string(raw_json_member(*raw_function, key).value_or("null"));
      } else {
        continue;  // Pydantic ignores undeclared Function fields.
      }
      if (!first) function_dump += ", ";
      first = false;
      function_dump += qvac_grid::detail::quote_json(key) + ": " + value;
    }
    function_dump += '}';
    parsed.function_schema_json =
        qvac_grid::detail::PythonJsonRoundTrip::normalize(function_dump);
    // The chat template receives each tool with fields type, function, then
    // defer_loading only when set; `tool | tojson` renders it with
    // json.dumps(ensure_ascii=False).
    const auto *tool_defer = optional(tool, "defer_loading");
    parsed.serialized_json = qvac_grid::detail::PythonJsonRoundTrip::normalize(
        "{\"type\": \"function\", \"function\": " + function_dump +
        (tool_defer != nullptr && !tool_defer->is_null()
             ? ", \"defer_loading\": " + serialize_json(*tool_defer, true)
             : std::string()) +
        "}");
    if (const auto *parameters = optional(function, "parameters");
        parameters != nullptr && !parameters->is_null()) {
      collect_schema_properties(*parameters, parsed.parameter_types);
    }
    tools.push_back(std::move(parsed));
  }
  return tools;
}

std::vector<qvac_grid::ChatToolCall>
parse_message_tool_calls(const qvac_grid::json::Value &value) {
  std::vector<qvac_grid::ChatToolCall> calls;
  for (const auto &call_value : value.array()) {
    const auto &call = call_value.object();
    if (const auto *type = optional(call, "type");
        type != nullptr && type->string() != "function")
      throw std::invalid_argument(
          "only function tool-call history is supported");
    const auto &function = call.at("function").object();
    qvac_grid::ChatToolCall parsed;
    parsed.name = function.at("name").string();
    if (parsed.name.empty() ||
        parsed.name.find_first_of("<>\r\n") != std::string::npos)
      throw std::invalid_argument("historical tool-call name is invalid");
    const auto &arguments_value = function.at("arguments");
    const qvac_grid::json::Value parsed_arguments =
        arguments_value.is_string() ? qvac_grid::json::parse(arguments_value.string())
                                    : arguments_value;
    for (const auto &[name, argument] : parsed_arguments.object()) {
      if (name.empty() || name.find_first_of("<>\r\n") != std::string::npos)
        throw std::invalid_argument(
            "historical tool-call argument name is invalid");
      parsed.arguments.push_back({name, argument.is_string()
                                            ? argument.string()
                                            : serialize_json(argument)});
    }
    calls.push_back(std::move(parsed));
  }
  return calls;
}
std::uint32_t json_count(const qvac_grid::json::Value &value,
                         std::string_view label) {
  const auto number = value.integer();
  if (number < 0 || number > 131072)
    throw std::invalid_argument(std::string(label) + " must be in [0, 131072]");
  return static_cast<std::uint32_t>(number);
}
std::uint32_t parse_top_logprobs(const json::Value& value, std::string_view field,
                                 std::int64_t vocab_size) {
  const auto count = value.integer();
  if (count < 0 || (vocab_size > 0 && count > vocab_size) ||
      count > std::numeric_limits<std::uint32_t>::max())
    throw std::invalid_argument(std::string(field) + " must be in [0, " +
        std::to_string(vocab_size) + "], got " + std::to_string(count) + ".");
  return static_cast<std::uint32_t>(count);
}

std::uint32_t parse_openai_n(const json::Value& value) {
  // n has a fixed API bound, independent of the per-HTTP-request sample cap.
  const auto count = json_count(value, "n");
  if (count < 1 || count > 128)
    throw std::invalid_argument("n must be in [1, 128]");
  return count;
}

std::uint32_t parse_sample_n(const json::Value& value, std::int64_t maximum) {
  // n: bools/floats/null are not Python integers.
  const std::string bound = maximum < 0 ? ">= 1"
      : "in [1, " + std::to_string(maximum) + "]";
  std::int64_t count = 0;
  if (value.is_integer_literal()) {
    try { count = value.integer(); }
    catch (const std::runtime_error&) {
      throw std::invalid_argument("n exceeds the native runtime's uint32 sample count");
    }
  }
  if (!value.is_integer_literal() || count < 1 ||
      (maximum >= 0 && count > maximum))
    throw std::invalid_argument("n must be an integer " + bound +
                                ", got " + json_text(value) + ".");
  if (static_cast<std::uint64_t>(count) >
      std::numeric_limits<std::uint32_t>::max())
    throw std::invalid_argument("n exceeds the native runtime's uint32 sample count");
  return static_cast<std::uint32_t>(count);
}

std::optional<std::uint32_t> chat_output_limit(const json::Value::Object& root) {
  // Validate both fields even if the other one takes precedence.
  const auto count = [&](std::string_view name) -> std::optional<std::uint32_t> {
    const auto* value = optional(root, name);
    if (!value || value->is_null()) return {};
    if (value->is_boolean())
      throw std::invalid_argument(std::string(name) + " must not be a boolean");
    return json_count(*value, name);
  };
  const auto completion = count("max_completion_tokens");
  const auto legacy = count("max_tokens");
  return completion ? completion : legacy;
}

std::int64_t parse_logprob_start_len(const json::Value& value, bool return_logprobs) {
  if (!return_logprobs || value.is_null()) return -1;
  if (!value.is_integer_literal() || value.integer() < -1)
    throw std::invalid_argument("logprob_start_len must be an integer >= -1");
  return value.integer();
}

std::vector<std::uint32_t> parse_token_ids(const qvac_grid::json::Value &value,
                                           std::string_view label) {
  if (!value.is_array())
    throw std::invalid_argument(
        std::string(label) + " must be a flat token ID array");
  std::vector<std::uint32_t> result;
  for (const auto &token : value.array()) {
    if (!token.is_number())
      throw std::invalid_argument(
          std::string(label) +
          " batching/nested values are not supported by this endpoint");
    const auto id = token.integer();
    if (id < 0 || id > std::numeric_limits<std::uint32_t>::max())
      throw std::invalid_argument(std::string(label) +
                                  " has an invalid token ID");
    result.push_back(static_cast<std::uint32_t>(id));
  }
  if (result.empty())
    throw std::invalid_argument(std::string(label) + " must not be empty");
  return result;
}
// Input and sampling validation. Unsupported features fail before
// tokenization/scheduling rather than losing intent.
void validate_request_features(const qvac_grid::json::Value::Object &values,
                               bool generate, std::int64_t vocab_size) {
  const auto present = [&](std::string_view name) {
    const auto* value = optional(values, name);
    return value && !value->is_null() ? value : nullptr;
  };
  if (const auto* ids = present("token_ids_logprob")) {
    if (!ids->is_array())
      throw std::invalid_argument("token_ids_logprob must be a flat list of integers.");
    for (const auto& id : ids->array()) {
      if (!id.is_integer_literal() && !id.is_boolean())
        throw std::invalid_argument("token_ids_logprob must be a flat list of integers.");
      const auto token = id.is_boolean() ? static_cast<std::int64_t>(id.boolean()) : id.integer();
      if (token < 0 || (vocab_size > 0 && token >= vocab_size))
        throw std::invalid_argument("token_ids_logprob contains out-of-vocabulary token id " +
            std::to_string(token) + "; valid range is [0, " + std::to_string(vocab_size) + ").");
    }
    throw std::invalid_argument("token_ids_logprob is not supported by the native runtime");
  }
  if (const auto* hidden = present("return_hidden_states")) {
    const auto capture = [](const qvac_grid::json::Value& mode) {
      if (mode.is_boolean()) return mode.boolean();
      if (mode.is_string() && mode.string() == "last") return true;
      throw std::invalid_argument("return_hidden_states must be a boolean or the string literal 'last'.");
    };
    bool requested = false;
    if (hidden->is_array()) {
      for (const auto& mode : hidden->array()) requested = capture(mode) || requested;
    } else {
      requested = capture(*hidden);
    }
    if (requested) throw std::invalid_argument(
        "The server is not configured to return hidden states. "
        "Please set `--return-hidden-states-mode last`, "
        "`--return-hidden-states-mode full`, or the legacy "
        "`--enable-return-hidden-states` flag.");
  }
  if (const auto* processor = present("custom_logit_processor"); processor &&
      !(processor->is_string() && processor->string().empty()))
    throw std::invalid_argument(
        "The server is not configured to enable custom logit processor. "
        "Please set `--enable-custom-logit-processor` to enable this feature.");
  if (const auto* lora = present("lora_path")) {
    std::string name;
    if (lora->is_string()) name = lora->string();
    else if (lora->is_array()) {
      for (const auto& item : lora->array()) {
        if (!item.is_null() && !item.is_string())
          throw std::invalid_argument("lora_path must be a string or a list of strings");
        if (!item.is_null() && !item.string().empty()) { name = item.string(); break; }
      }
      // A nonempty list counts as set even when every adapter is unset.
      if (name.empty() && !lora->array().empty()) name = "None";
    } else throw std::invalid_argument("lora_path must be a string or a list of strings");
    if (!name.empty())
      throw std::invalid_argument("LoRA adapter '" + name + "' was requested, but LoRA is not enabled. "
          "Please launch the server with --enable-lora flag and preload adapters "
          "using --lora-paths or /load_lora_adapter endpoint.");
  }
  for (const auto name : {"custom_params", "spaces_between_special_tokens"})
    if (present(name))
      throw std::invalid_argument(std::string(name) + " is not supported by the native runtime");
  if (const auto* watermark = present("watermark")) {
    // watermarking.core normalization with watermarking disabled at startup.
    if (!watermark->is_object()) throw std::invalid_argument("watermark must be an object");
    const auto& config = watermark->object();
    for (const auto& [key, value] : config)
      if (key != "enabled" && key != "key" && key != "context_window")
        throw std::invalid_argument("watermark contains unknown fields");
    const auto* enabled = optional(config, "enabled");
    const auto* key = optional(config, "key");
    const auto* window = optional(config, "context_window");
    if (enabled && !enabled->is_null() && !enabled->is_boolean())
      throw std::invalid_argument("watermark enabled must be a boolean");
    if (key && !key->is_null()) {
      if (!key->is_string()) throw std::invalid_argument("watermark key must be a hex string");
      std::string_view digits = key->string();
      if (digits.starts_with("0x") || digits.starts_with("0X")) digits.remove_prefix(2);
      if (digits.empty() || digits.size() > 16)
        throw std::invalid_argument("watermark key must contain 1 to 16 hex digits");
      if (digits.find_first_not_of("0123456789abcdefABCDEF") != std::string_view::npos)
        throw std::invalid_argument("watermark key must contain only hex digits");
    }
    if (window && !window->is_null()) {
      if (!window->is_integer_literal() || window->integer() < 1)
        throw std::invalid_argument("watermark context_window must be a positive integer");
      // The server's watermark context_window is the default (4); no
      // watermark-config flag is exposed.
      constexpr int kDefaultWatermarkContextWindow = 4;
      if (window->integer() > kDefaultWatermarkContextWindow)
        throw std::invalid_argument("request watermark context_window cannot exceed the server's watermark context_window");
    }
    if (enabled && enabled->is_boolean() && !enabled->boolean()) {
      if (key && !key->is_null())
        throw std::invalid_argument("request watermark key cannot be combined with enabled=false");
      throw std::invalid_argument("watermark is not supported by the native runtime");
    }
    if ((!enabled || enabled->is_null()) && (!key || key->is_null()))
      throw std::invalid_argument("request watermark must set enabled or key");
    throw std::invalid_argument("request watermarking requires the server to enable --enable-watermark");
  }
  if (const auto* beam = present("beam_width")) {
    const auto width = beam->integer();
    if (width < 1)
      throw std::invalid_argument("beam_width must be at least 1, got " + std::to_string(width) + ".");
    if (width > 1)
      throw std::invalid_argument("beam_width is not supported by the native runtime");
  }
  if (generate && present("structural_tag"))
    throw std::invalid_argument("structural_tag is not supported by the native /generate endpoint");
}

// Sampling parameter validation and normalization, plus the request schema's
// shapes. `vocab_size` is model config vocab_size (0 = unknown).
void parse_sampling(const qvac_grid::json::Value::Object &values,
                    GenerationRequest &request, std::int64_t vocab_size) {
  auto &sampling = request.sampling;
  if (const auto *v = optional(values, "temperature"))
    sampling.temperature = v->number();
  if (const auto *v = optional(values, "top_k")) {
    const auto n = v->integer();
    if (n != -1 && n < 1)
      throw std::invalid_argument("top_k must be -1 or at least 1");
    sampling.top_k = n;
  }
  if (const auto *v = optional(values, "top_p"))
    sampling.top_p = v->number();
  if (const auto *v = optional(values, "min_p"))
    sampling.min_p = v->number();
  if (const auto *v = optional(values, "repetition_penalty"))
    sampling.repetition_penalty = v->number();
  if (const auto *v = optional(values, "presence_penalty"))
    sampling.presence_penalty = v->number();
  if (const auto *v = optional(values, "frequency_penalty"))
    sampling.frequency_penalty = v->number();
  if (const auto *v = optional(values, "logit_bias"); v != nullptr &&
                                                      !v->is_null()) {
    sampling.logit_bias.clear();
    for (const auto &[key, value] : v->object()) {
      // `0 <= int(token_id) < vocab_size`. Python
      // int() accepts surrounding whitespace and a sign; anything else is a
      // ValueError with int()'s own message.
      const std::string_view trimmed = qvac_grid::detail::python_strip(key);
      std::int64_t token = 0;
      std::string_view digits = trimmed;
      bool negative = false;
      if (!digits.empty() && (digits.front() == '+' || digits.front() == '-')) {
        negative = digits.front() == '-';
        digits.remove_prefix(1);
      }
      const auto [end, error] =
          std::from_chars(digits.data(), digits.data() + digits.size(), token);
      if (digits.empty() || error != std::errc{} ||
          end != digits.data() + digits.size())
        throw std::invalid_argument(
            "invalid literal for int() with base 10: '" + key + "'");
      if (negative)
        token = -token;
      if (token < 0 || (vocab_size > 0 && token >= vocab_size))
        throw std::invalid_argument(
            "logit_bias must has keys in [0, " +
            std::to_string(vocab_size > 0 ? vocab_size - 1 : 0) + "], got " +
            key + ".");
      if (!value.is_number() || !std::isfinite(value.number()) ||
          std::abs(value.number()) > 1e30)
        throw std::invalid_argument(
            "logit_bias values must be finite numbers with magnitude <= 1e30");
      sampling.logit_bias.emplace_back(token, static_cast<float>(value.number()));
    }
  }
  if (const auto *v = optional(values, "ignore_eos"))
    sampling.ignore_eos = v->boolean();
  const auto min_key = request.endpoint == EndpointKind::Generate ? "min_new_tokens" : "min_tokens";
  if (const auto *v = optional(values, min_key); v && !v->is_null())
    sampling.min_new_tokens = json_count(*v, min_key);
  if (const auto *v = optional(values, "stop_token_ids")) {
    sampling.stop_token_ids.clear();
    for (const auto &token : v->array()) {
      const auto id = token.integer();
      if (id < 0 || id > std::numeric_limits<std::uint32_t>::max())
        throw std::invalid_argument("stop_token_ids has an invalid ID");
      sampling.stop_token_ids.push_back(static_cast<std::uint32_t>(id));
    }
  }
  // sampling_seed, which the OpenAI APIs take as seed.
  for (const char *key : {"seed", "sampling_seed"}) {
    if (const auto *v = optional(values, key); v != nullptr && !v->is_null()) {
      if (std::string_view(key) == "sampling_seed" &&
          !v->is_integer_literal() && !v->is_boolean())
        throw std::invalid_argument("sampling_seed must be an integer");
      std::int64_t seed;
      try {
        seed = v->is_boolean() ? static_cast<std::int64_t>(v->boolean()) : v->integer();
      } catch (const std::exception &) {
        throw std::invalid_argument("sampling_seed must be in [-2**63, 2**63 - 1]");
      }
      // The sampler stores the int64 seed's bit pattern in uint64: negative
      // seeds keep all 64 bits.
      sampling.seed = static_cast<std::uint64_t>(seed);
    }
  }
  if (const auto *v = optional(values, "stop"); v != nullptr && !v->is_null()) {
    sampling.stop_strs.clear();
    if (v->is_string())
      sampling.stop_strs.push_back(v->string());
    else
      for (const auto &item : v->array())
        sampling.stop_strs.push_back(item.string());
    // At most 32 stop strings.
    if (sampling.stop_strs.size() > 32)
      throw std::invalid_argument(
          "at most 32 stop strings are allowed, got " +
          std::to_string(sampling.stop_strs.size()));
  }
  if (const auto *v = optional(values, "stop_regex"); v && !v->is_null()) {
    sampling.stop_regex_strs.clear();
    if (v->is_string()) sampling.stop_regex_strs.push_back(v->string());
    else for (const auto& item : v->array()) sampling.stop_regex_strs.push_back(item.string());
    (void)qvac_grid::stop_regex_max_len(sampling.stop_regex_strs);
  }
  if (const auto *v = optional(values, "no_stop_trim"); v != nullptr &&
                                                        !v->is_null())
    request.no_stop_trim = v->boolean();
  if (const auto *v = optional(values, "skip_special_tokens");
      v != nullptr && !v->is_null())
    request.skip_special_tokens = v->boolean();
}
// SGLANG_TOOL_STRICT_LEVEL (OFF, FUNCTION, PARAMETER), read per request.
int tool_strict_level() {
  const char *value = std::getenv("SGLANG_TOOL_STRICT_LEVEL");
  if (value == nullptr || *value == '\0')
    return 0;
  const std::string_view text = qvac_grid::detail::python_strip(value);
  int level = 0;
  const auto [end, error] =
      std::from_chars(text.data(), text.data() + text.size(), level);
  if (error != std::errc{} || end != text.data() + text.size())
    throw std::invalid_argument(
        "SGLANG_TOOL_STRICT_LEVEL is not a valid integer");
  return level;
}

// Serializes a parsed JSON value (integers retain all 64 bits).
std::string json_text(const qvac_grid::json::Value &value) {
  if (value.is_null())
    return "null";
  if (value.is_boolean())
    return value.boolean() ? "true" : "false";
  if (value.is_integer())
    return std::to_string(value.integer());
  if (value.is_number()) {
    char buffer[40];
    std::snprintf(buffer, sizeof(buffer), "%.17g", value.number());
    return buffer;
  }
  if (value.is_string())
    return quoted_json(value.string());
  std::string output;
  if (value.is_array()) {
    output = "[";
    for (std::size_t i = 0; i < value.array().size(); ++i)
      output += (i ? "," : "") + json_text(value.array()[i]);
    return output + "]";
  }
  output = "{";
  bool first = true;
  for (const auto &[key, member] : value.object()) {
    output += (first ? "" : ",") + quoted_json(key) + ":" + json_text(member);
    first = false;
  }
  return output + "}";
}


std::string uuid4_hex() {
  static thread_local std::mt19937_64 engine{[] {
    std::random_device device;
    return (static_cast<std::uint64_t>(device()) << 32U) ^ device();
  }()};
  std::uint64_t high = engine();
  std::uint64_t low = engine();
  high = (high & 0xffffffffffff0fffULL) | 0x0000000000004000ULL;
  low = (low & 0x3fffffffffffffffULL) | 0x8000000000000000ULL;
  char buffer[33];
  std::snprintf(buffer, sizeof(buffer), "%016llx%016llx",
                static_cast<unsigned long long>(high),
                static_cast<unsigned long long>(low));
  return std::string(buffer, 32);
}
// int(time.time()) behind every `created` field.
std::int64_t unix_seconds() {
  return static_cast<std::int64_t>(std::time(nullptr));
}
// The wall-clock value behind meta_info.response_sent_to_client_ts.
double unix_seconds_realtime() {
  return std::chrono::duration<double>(
             std::chrono::system_clock::now().time_since_epoch())
      .count();
}
std::string quoted_json(std::string_view text) {
  return "\"" + json_escape(text) + "\"";
}
std::string optional_string_json(const std::optional<std::string> &text) {
  return text ? quoted_json(*text) : "null";
}
std::string_view finish_type_name(FinishInfo::Type type) {
  switch (type) {
  case FinishInfo::Type::Stop:
    return "stop";
  case FinishInfo::Type::Length:
    return "length";
  case FinishInfo::Type::Abort:
    return "abort";
  }
  return "abort";
}
std::string matched_stop_json(const FinishInfo &finish) {
  if (finish.type != FinishInfo::Type::Stop)
    return "null";
  if (finish.matched_token_id)
    return std::to_string(*finish.matched_token_id);
  return optional_string_json(finish.matched_string);
}
std::string finish_reason_json(const FinishInfo &finish) {
  switch (finish.type) {
  case FinishInfo::Type::Stop:
    return "{\"type\":\"stop\",\"matched\":" + matched_stop_json(finish) + "}";
  case FinishInfo::Type::Length:
    return "{\"type\":\"length\",\"length\":" + std::to_string(finish.length) +
           "}";
  case FinishInfo::Type::Abort:
    break;
  }
  return "{\"type\":\"abort\",\"message\":" + quoted_json(finish.message) +
         ",\"status_code\":" +
         (finish.status_code ? std::to_string(*finish.status_code) : "null") +
         ",\"err_type\":" + optional_string_json(finish.err_type) + "}";
}

// --enable-cache-report (default off).
bool enable_cache_report = false;

// UsageInfo: with --enable-cache-report, publish radix-prefix reuse through
// OpenAI's cached_tokens field, including zero on a miss. With reporting
// disabled, chat/non-stream responses use None and completion usage chunks omit
// it.
std::string usage_json(std::size_t prompt_tokens, std::size_t completion_tokens,
                       std::size_t cached_tokens,
                       std::size_t reasoning_tokens, bool exclude_none) {
  cached_tokens = enable_cache_report ? std::min(cached_tokens, prompt_tokens) : 0;
  const std::string prompt_details =
      enable_cache_report
          ? ",\"prompt_tokens_details\":{\"cached_tokens\":" +
                std::to_string(cached_tokens) + "}"
          : (exclude_none ? "" : ",\"prompt_tokens_details\":null");
  return "{\"prompt_tokens\":" + std::to_string(prompt_tokens) +
         ",\"total_tokens\":" +
         std::to_string(prompt_tokens + completion_tokens) +
         ",\"completion_tokens\":" + std::to_string(completion_tokens) +
         prompt_details +
         ",\"reasoning_tokens\":" + std::to_string(reasoning_tokens) +
         (reasoning_tokens > 0
              ? ",\"completion_tokens_details\":{\"reasoning_tokens\":" +
                    std::to_string(reasoning_tokens) + "}"
              : (exclude_none ? "" : ",\"completion_tokens_details\":null")) + "}";
}
std::string continuous_usage_json(std::size_t prompt_tokens, std::size_t completion_tokens,
                                  std::optional<std::size_t> cached_tokens, std::size_t reasoning_tokens) {
  // Cached details appear only on chat chunks when cache reporting is enabled,
  // including zero on a cache miss; completion chunks never carry them.
  std::string result = usage_json(prompt_tokens, completion_tokens, cached_tokens.value_or(0), reasoning_tokens, false);
  if (enable_cache_report && !cached_tokens) {
    const auto begin = result.find("\"prompt_tokens_details\":{");
    const auto end = result.find('}', begin);
    result.replace(begin, end - begin + 1, "\"prompt_tokens_details\":null");
  }
  return result;
}

// Output tokens up to and including the first think_end_ids match, or every
// output token when it never appears. Only require_reasoning requests count
// (think_end_ids is empty otherwise).
std::size_t
reasoning_token_count(const std::vector<std::uint32_t> &output_ids,
                      const std::vector<std::uint32_t> &think_end_ids) {
  if (think_end_ids.empty())
    return 0;
  for (std::size_t start = 0;
       start + think_end_ids.size() <= output_ids.size(); ++start)
    if (std::equal(think_end_ids.begin(), think_end_ids.end(),
                   output_ids.begin() + static_cast<std::ptrdiff_t>(start)))
      return start + think_end_ids.size();
  return output_ids.size();
}

// Stop trimming for the token case: a Stop finish with a matched token id drops
// that (last) token unless no_stop_trim.
std::vector<std::uint32_t>
visible_output_token_ids(const std::vector<std::uint32_t> &token_ids,
                         const std::optional<qvac_grid::GenerationFinishReason> &finish,
                         bool no_stop_trim) {
  std::vector<std::uint32_t> visible = token_ids;
  if (!no_stop_trim && finish &&
      finish->kind == qvac_grid::GenerationFinishReasonKind::Stop &&
      finish->matched_token_id && !visible.empty() &&
      visible.back() == *finish->matched_token_id)
    visible.pop_back();
  return visible;
}

// A speculative decode event can contain several accepted tokens ending in EOS,
// while the terminal event that carries FinishReason arrives separately. That
// pending stop token is never exposed: if it reached the DeepSeek tool parser
// with skip_special_tokens, the parser would buffer the entire multi-token
// delta as a possible "<｜...｜>" DSML marker and drop the preceding ordinary
// text at stream end.
std::vector<std::uint32_t> stream_visible_output_token_ids(
    const std::vector<std::uint32_t> &token_ids,
    const std::optional<qvac_grid::GenerationFinishReason> &finish,
    bool no_stop_trim, const std::vector<std::int64_t> &stop_token_ids,
    qvac_grid::NativeDetokenizerManager &detokenizer) {
  std::vector<std::uint32_t> visible =
      visible_output_token_ids(token_ids, finish, no_stop_trim);
  if (!no_stop_trim && !finish && !visible.empty()) {
    const std::uint32_t last = visible.back();
    const bool requested_stop =
        std::find(stop_token_ids.begin(), stop_token_ids.end(), last) !=
        stop_token_ids.end();
    // Model-default EOS IDs are resolved inside the rank worker and therefore
    // are not necessarily present in the HTTP request's sampling parameters.
    // A provisional special token is safe to defer: if it is not a stop token,
    // the next cumulative event reintroduces it before the following text.
    const bool special =
        detokenizer.decode({last}, true).empty() &&
        !detokenizer.decode({last}, false).empty();
    if (requested_stop || special) visible.pop_back();
  }
  return visible;
}

// /generate meta_info.output_token_logprobs / output_top_logprobs:
// [[logprob, token_id, text|null], ...].
std::string generate_logprob_entries_json(
    const std::vector<qvac_grid::GenerationEvent::TokenLogprob> &entries,
    qvac_grid::NativeDetokenizerManager &detokenizer, bool with_text, bool top) {
  const auto entry_json = [&](std::uint32_t token_id, float logprob) {
    std::string text = "null";
    if (with_text)
      text = quoted_json(detokenizer.decode({token_id}, false));
    return "[" + number_json(logprob) + "," + std::to_string(token_id) + "," +
           text + "]";
  };
  std::string output = "[";
  for (std::size_t index = 0; index < entries.size(); ++index) {
    if (index)
      output.push_back(',');
    const auto &entry = entries[index];
    if (!top) {
      output += entry_json(entry.token_id, entry.logprob);
      continue;
    }
    output.push_back('[');
    for (std::size_t position = 0; position < entry.top_logprobs.size();
         ++position) {
      if (position)
        output.push_back(',');
      output += entry_json(entry.top_logprobs[position].first,
                           entry.top_logprobs[position].second);
    }
    output.push_back(']');
  }
  return output + ']';
}
// The logprob members of a /generate meta_info (empty when the request did not
// ask for logprobs): input_token_logprobs is always present (empty without
// logprob_start_len), input_top_logprobs / output_top_logprobs when
// top_logprobs_num > 0.
std::string generate_logprob_members(
    const GenerationRequest &request,
    const std::vector<qvac_grid::GenerationEvent::InputTokenLogprob> &inputs,
    const std::vector<qvac_grid::GenerationEvent::TokenLogprob> &entries,
    qvac_grid::NativeDetokenizerManager &detokenizer) {
  if (!request.return_logprobs)
    return {};
  const bool with_text = request.return_text_in_logprobs;
  const auto entry_json = [&](std::optional<float> logprob,
                              std::uint32_t token_id) {
    std::string text = "null";
    if (with_text)
      text = quoted_json(detokenizer.decode({token_id}, false));
    return "[" + (logprob ? number_json(*logprob) : std::string("null")) +
           "," + std::to_string(token_id) + "," + text + "]";
  };
  std::string input_tokens = "[";
  std::string input_top = "[";
  for (std::size_t index = 0; index < inputs.size(); ++index) {
    if (index) {
      input_tokens.push_back(',');
      input_top.push_back(',');
    }
    const auto &entry = inputs[index];
    input_tokens += entry_json(entry.logprob, entry.token_id);
    if (!entry.logprob) {
      input_top += "null";
      continue;
    }
    input_top.push_back('[');
    for (std::size_t position = 0; position < entry.top_logprobs.size();
         ++position) {
      if (position)
        input_top.push_back(',');
      input_top += entry_json(entry.top_logprobs[position].second,
                              entry.top_logprobs[position].first);
    }
    input_top.push_back(']');
  }
  std::string output =
      ",\"input_token_logprobs\":" + input_tokens + "]" +
      ",\"output_token_logprobs\":" +
      generate_logprob_entries_json(entries, detokenizer, with_text, false) +
      ",\"output_token_logprobs_length\":" + std::to_string(entries.size());
  if (request.top_logprobs > 0)
    output += ",\"input_top_logprobs\":" + input_top + "]" +
              ",\"output_top_logprobs\":" +
              generate_logprob_entries_json(entries, detokenizer, with_text,
                                            true);
  return output;
}
// http.HTTPStatus(...).name / .phrase for the statuses this server emits.
std::string_view http_status_name(int status) {
  switch (status) {
  case 400:
    return "BAD_REQUEST";
  case 401:
    return "UNAUTHORIZED";
  case 404:
    return "NOT_FOUND";
  case 429:
    return "TOO_MANY_REQUESTS";
  case 500:
    return "INTERNAL_SERVER_ERROR";
  case 503:
    return "SERVICE_UNAVAILABLE";
  default:
    return "INTERNAL_SERVER_ERROR";
  }
}
std::string http_status_phrase(int status) {
  switch (status) {
  case 204:
    return "No Content";
  case 400:
    return "Bad Request";
  case 401:
    return "Unauthorized";
  case 404:
    return "Not Found";
  case 429:
    return "Too Many Requests";
  case 500:
    return "Internal Server Error";
  case 503:
    return "Service Unavailable";
  default:
    return "OK";
  }
}
// The flat ErrorResponse body {object, message, type, param, code} that every
// OpenAI error response carries.
std::string openai_error_json(int status, std::string_view message,
                              std::string_view type) {
  return "{\"object\":\"error\",\"message\":" + quoted_json(message) +
         ",\"type\":" + quoted_json(type) +
         ",\"param\":null,\"code\":" + std::to_string(status) + "}";
}
// The streaming form: the same body under "error".
std::string streaming_error_json(int status, std::string_view message,
                                 std::string_view type) {
  return "{\"error\":" + openai_error_json(status, message, type) + "}";
}
// The /generate error body for a ValueError-class rejection.
std::string generate_error_json(std::string_view message) {
  return "{\"error\":{\"message\":" + quoted_json(message) + "}}";
}
// The error chunk that ends a failed /generate stream.
std::string generate_stream_error_json(int status, std::string_view message) {
  return "{\"error\":{\"message\":" + quoted_json(message) +
         ",\"type\":\"invalid_request_error\",\"code\":" +
         std::to_string(status) + ",\"retryable\":false}}";
}
Response error_response(int status, std::string_view message,
                        std::string_view type) {
  return {status, http_status_phrase(status),
          openai_error_json(status, message, type)};
}

std::optional<int>
terminal_error_status(const qvac_grid::GenerationFinishReason &reason) {
  // FINISH_ABORT.status_code set by the scheduler (400 for a request it
  // refused).
  if (reason.status_code)
    return static_cast<int>(*reason.status_code);
  if (reason.kind == qvac_grid::GenerationFinishReasonKind::Abort &&
      (reason.message == "Request waiting timeout reached." ||
       reason.message == "Request running timeout reached.")) {
    return 503;
  }
  if (reason.kind != qvac_grid::GenerationFinishReasonKind::Error) {
    return std::nullopt;
  }
  const std::string_view message(reason.message);
  const bool resource = message.find("out of memory") != std::string_view::npos ||
                        message.find("exhausted") != std::string_view::npos ||
                        message.find("cannot fit") != std::string_view::npos;
  return resource ? 503 : 500;
}

// The FINISH_* dict for a runtime finish reason. A matched stop string is
// FINISH_MATCHED_STR; when this server matched it (text_stop), it wins over
// the runtime's reason, which only reports the cancel issued after it.
FinishInfo make_finish_info(const qvac_grid::GenerationFinishReason &reason,
                            std::size_t completion_tokens,
                            const std::optional<std::string> &matched_stop) {
  FinishInfo info;
  if (matched_stop) {
    info.matched_string = *matched_stop;
    return info;
  }
  switch (reason.kind) {
  case qvac_grid::GenerationFinishReasonKind::Stop:
    info.matched_token_id = reason.matched_token_id;
    break;
  case qvac_grid::GenerationFinishReasonKind::Length:
    info.type = FinishInfo::Type::Length;
    info.length = completion_tokens;
    break;
  case qvac_grid::GenerationFinishReasonKind::Abort:
  case qvac_grid::GenerationFinishReasonKind::Error:
    // FINISH_ABORT(): "Aborted" for a graceful abort; timeouts and worker
    // errors carry their message plus the HTTP status the scheduler attaches.
    info.type = FinishInfo::Type::Abort;
    info.message = reason.message.empty() ? "Aborted" : reason.message;
    info.status_code = terminal_error_status(reason);
    info.err_type = reason.err_type;
    break;
  }
  return info;
}
// Serving has immutable checkpoint weights (no live weight-update endpoint),
// so one span covers all generated tokens, including a matched stop token.
std::string weight_versions_json(std::size_t output_tokens) {
  return "[{\"version\":\"default\",\"start\":0,\"end\":" +
         std::to_string(output_tokens) + "}]";
}
std::string weight_version_metadata_json(std::size_t output_tokens) {
  return "{\"weight_version\":\"default\",\"weight_versions\":" +
         weight_versions_json(output_tokens) + "}";
}
std::string meta_info_json(const MetaInfo &meta) {
  std::string output =
      "{\"id\":" + quoted_json(meta.id) + ",\"finish_reason\":" +
      (meta.finish ? finish_reason_json(*meta.finish) : "null") +
      ",\"prompt_tokens\":" + std::to_string(meta.prompt_tokens) +
      ",\"weight_version\":\"default\"" +
      (meta.finish ? ",\"weight_versions\":" +
                         weight_versions_json(meta.completion_tokens)
                   : "") +
      ",\"num_retractions\":" + std::to_string(meta.retraction_count) +
      meta.logprob_members +
      ",\"reasoning_tokens\":" + std::to_string(meta.reasoning_tokens) +
      ",\"completion_tokens\":" + std::to_string(meta.completion_tokens) +
      ",\"cached_tokens\":" + std::to_string(meta.cached_tokens);
  output += ",\"cached_tokens_details\":";
  if (meta.cached_tokens_device || meta.cached_tokens_host || meta.cached_tokens_storage) {
    output += "{\"device\":" + std::to_string(meta.cached_tokens_device) +
              ",\"host\":" + std::to_string(meta.cached_tokens_host);
    // In PD mode decode reports a prefill-side L3 hit without a backend.
    if (meta.cached_tokens_storage || !meta.storage_backend.empty())
      output += ",\"storage\":" + std::to_string(meta.cached_tokens_storage);
    if (!meta.storage_backend.empty())
      output += ",\"storage_backend\":" + quoted_json(meta.storage_backend);
    output += "}";
  } else if (meta.cached_tokens) {
    output += "{\"device\":" + std::to_string(meta.cached_tokens) +
              ",\"host\":0}";
  } else {
    output += "null";
  }
  if (meta.e2e_latency)
    output += ",\"e2e_latency\":" + number_json(*meta.e2e_latency);
  if (meta.dp_rank)
    output += ",\"dp_rank\":" + std::to_string(*meta.dp_rank);
  output += meta.spec_members;
  if (meta.response_sent_to_client_ts)
    output += ",\"response_sent_to_client_ts\":" +
              number_json(*meta.response_sent_to_client_ts);
  return output + "}";
}
MetaInfo choice_meta_info(const GenerationRequest &request,
                          const ChoiceOutput &choice,
                          qvac_grid::NativeDetokenizerManager &detokenizer) {
  MetaInfo meta;
  meta.id = request.request_id;
  meta.finish = choice.finish;
  meta.prompt_tokens = request.prompt_token_ids.size();
  meta.completion_tokens = choice.completion_tokens;
  meta.cached_tokens = choice.cached_tokens;
  meta.cached_tokens_device = choice.result.cached_tokens_device;
  meta.cached_tokens_host = choice.result.cached_tokens_host;
  meta.cached_tokens_storage = choice.result.cached_tokens_storage;
  meta.storage_backend = choice.result.storage_backend;
  meta.retraction_count = choice.result.retraction_count;
  meta.dp_rank = choice.result.dp_rank;
  meta.reasoning_tokens = choice.reasoning_tokens;
  meta.logprob_members = generate_logprob_members(
      request, choice.result.input_logprobs, choice.result.output_logprobs,
      detokenizer);
  meta.e2e_latency = choice.e2e_latency;
  const auto& r = choice.result;
  if (r.spec_verify_ct > 0 && r.spec_num_proposed_drafts > 0) {
    const std::string correct = std::to_string(r.spec_num_correct_drafts);
    const std::string proposed = std::to_string(r.spec_num_proposed_drafts);
    meta.spec_members =
        ",\"spec_accept_rate\":" +
        number_json(static_cast<double>(r.spec_num_correct_drafts) /
                    static_cast<double>(r.spec_num_proposed_drafts)) +
        ",\"spec_accept_length\":" +
        number_json(static_cast<double>(choice.completion_tokens) /
                    static_cast<double>(r.spec_verify_ct)) +
        ",\"spec_num_correct_drafts\":" + correct + ",\"spec_num_proposed_drafts\":" + proposed +
        ",\"spec_verify_ct\":" + std::to_string(r.spec_verify_ct);
    if (!r.spec_correct_drafts_histogram.empty()) {
      std::string histogram = "[";
      for (std::size_t i = 0; i < r.spec_correct_drafts_histogram.size(); ++i)
        histogram += (i ? "," : "") + std::to_string(r.spec_correct_drafts_histogram[i]);
      histogram += "]";
      meta.spec_members += ",\"spec_correct_drafts_histogram\":" + histogram;
    }
  }
  return meta;
}
// A /generate output dict (streamed non-incrementally: accumulated text and
// output_ids on every chunk; the same dict is the non-stream response).
std::string generate_chunk_json(std::string_view text,
                                const std::vector<std::uint32_t> &output_ids,
                                const MetaInfo &meta) {
  return "{\"text\":" + quoted_json(text) + ",\"output_ids\":" +
         ids_json(output_ids) + ",\"meta_info\":" + meta_info_json(meta) + "}";
}
std::string generate_response_json(const ChoiceOutput &choice,
                                   const GenerationRequest &request,
                                   qvac_grid::NativeDetokenizerManager &detokenizer) {
  MetaInfo meta = choice_meta_info(request, choice, detokenizer);
  meta.response_sent_to_client_ts = unix_seconds_realtime();
  // Only the text is trimmed; the output ids stay untrimmed, so a matched stop
  // token stays in the ids.
  return generate_chunk_json(choice.result.text, choice.result.output_token_ids,
                             meta);
}
// ChatCompletionResponse / CompletionResponse: metadata is
// build_endpoint_weight_version_metadata and sglext is popped when unset.
std::string openai_response_json(const std::vector<ChoiceOutput> &choices,
                                 std::string_view model,
                                 const GenerationRequest &request,
                                 qvac_grid::NativeDetokenizerManager &detokenizer) {
  if (choices.empty())
    throw std::logic_error("completion response has no candidates");
  const bool chat = request.endpoint == EndpointKind::ChatCompletion;
  std::string rendered = "[";
  std::size_t completion_tokens = 0;
  std::size_t reasoning_tokens = 0;
  std::size_t cached_tokens = 0;
  for (std::size_t index = 0; index < choices.size(); ++index) {
    if (index)
      rendered.push_back(',');
    rendered += chat ? chat_choice_json(choices[index], request, index, detokenizer)
                     : completion_choice_json(choices[index], request, index,
                                              detokenizer);
    completion_tokens += choices[index].completion_tokens;
    reasoning_tokens += choices[index].reasoning_tokens;
    cached_tokens = std::max(cached_tokens, choices[index].cached_tokens);
  }
  rendered.push_back(']');
  return "{\"id\":" + quoted_json(request.request_id) + ",\"object\":\"" +
         (chat ? "chat.completion" : "text_completion") +
         "\",\"created\":" + std::to_string(unix_seconds()) +
         ",\"model\":" + quoted_json(model) + ",\"choices\":" + rendered +
         ",\"usage\":" +
         usage_json(request.prompt_token_ids.size(), completion_tokens,
                    cached_tokens, reasoning_tokens, false) +
         ",\"metadata\":" +
         weight_version_metadata_json(choices.front().completion_tokens) + "}";
}

// ModelConfig.vocab_size = hf_text_config.vocab_size (0 when unavailable):
// the bound sampling validation applies to logit_bias keys and serving_tokenize
// applies to detokenized IDs. Multimodal checkpoints keep it in text_config, as
// ModelConfig::from_json reads their text fields.
std::int64_t read_vocab_size(const std::filesystem::path &model_directory) {
  try {
    std::ifstream input(model_directory / "config.json");
    if (!input)
      return 0;
    const std::string contents((std::istreambuf_iterator<char>(input)), {});
    const qvac_grid::json::Value config = qvac_grid::json::parse(contents);
    const auto *text = optional(config.object(), "text_config");
    if (const auto *value = optional(
            text != nullptr && text->is_object() ? text->object() : config.object(),
            "vocab_size");
        value != nullptr && value->is_number())
      return value->integer();
  } catch (const std::exception &) {
  }
  return 0;
}

} // namespace qvac_grid::http
