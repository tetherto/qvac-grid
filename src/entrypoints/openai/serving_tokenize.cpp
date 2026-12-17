#include "qvac_grid/entrypoints/openai/serving_tokenize.h"
#include "qvac_grid/entrypoints/http_json.h"

#include <fstream>
#include <limits>
#include <cmath>
#include <algorithm>
#include <regex>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <optional>

namespace qvac_grid {
namespace {
using namespace http_json;

// FastAPI validates the public Pydantic schema before invoking the serving
// method. Preserve its error locations, union alternatives and HTTP envelope.
std::string python_string(std::string_view value) {
  const char quote = value.find('\'') != value.npos && value.find('"') == value.npos ? '"' : '\'';
  std::string out(1, quote);
  constexpr char hex[] = "0123456789abcdef";
  for (const unsigned char c : value) {
    if (c == quote || c == '\\') { out += '\\'; out += c; }
    else if (c == '\n') out += "\\n";
    else if (c == '\r') out += "\\r";
    else if (c == '\t') out += "\\t";
    else if (c < 32 || c == 127) { out += "\\x"; out += hex[c >> 4]; out += hex[c & 15]; }
    else out += c;
  }
  return out + quote;
}
std::string python_repr(const json::Value& value) {
  if (value.is_null()) return "None";
  if (value.is_boolean()) return value.boolean() ? "True" : "False";
  if (value.is_string()) return python_string(value.string());
  if (value.is_integer_literal()) return value.integer_literal();
  if (value.is_number()) {
    char buffer[64];
    const auto end = std::to_chars(buffer, buffer + sizeof(buffer), value.number()).ptr;
    std::string out(buffer, end);
    if (out.find_first_of(".eE") == out.npos) out += ".0";
    return out;
  }
  std::string out = value.is_array() ? "[" : "{";
  const auto append = [&](std::string item) {
    if (out.size() > 1) out += ", ";
    out += item;
  };
  if (value.is_array()) for (const auto& item : value.array()) append(python_repr(item));
  else for (const auto& [key, item] : value.object()) append(python_string(key) + ": " + python_repr(item));
  return out + (value.is_array() ? "]" : "}");
}

using Errors = std::vector<std::string>;
using Location = std::vector<std::string>;
void validation_error(Errors& errors, const Location& loc, std::string_view type,
    std::string_view message, const json::Value& input, std::string_view context = {},
    std::string_view input_repr = {}) {
  std::string location = "('body',";
  for (const auto& component : loc) location += " " + component + ",";
  if (!loc.empty()) location.pop_back();
  location += ')';
  std::string error = "{'type': " + python_string(type) + ", 'loc': " + location +
      ", 'msg': " + python_string(message) + ", 'input': " +
      (input_repr.empty() ? python_repr(input) : std::string(input_repr));
  if (!context.empty()) error += ", 'ctx': " + std::string(context);
  errors.push_back(error + '}');
}
void check_bool(Errors& errors, const json::Value& value, const Location& loc) {
  if (value.is_boolean()) return;
  if (value.is_number() && (value.number() == 0 || value.number() == 1)) return;
  if (value.is_string()) {
    auto text = value.string();
    for (char& c : text) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    for (const auto allowed : {"true", "false", "0", "1", "on", "off", "yes", "no", "y", "n", "t", "f"})
      if (text == allowed) return;
  }
  const bool parsing = value.is_string() || (value.is_number() &&
      std::isfinite(value.number()) && std::trunc(value.number()) == value.number());
  validation_error(errors, loc, parsing ? "bool_parsing" : "bool_type", parsing
      ? "Input should be a valid boolean, unable to interpret input" : "Input should be a valid boolean", value);
}
void check_int(Errors& errors, const json::Value& value, const Location& loc) {
  if (value.is_boolean() || value.is_integer_literal()) return;
  if (value.is_number() && std::isfinite(value.number()) && std::trunc(value.number()) == value.number()) return;
  if (value.is_string()) {
    static const std::regex integer(R"(^\s*[+-]?[0-9]+(?:_[0-9]+)*(?:\.0+)?\s*$)");
    if (std::regex_match(value.string(), integer)) return;
  }
  const auto type = value.is_string() ? "int_parsing" : value.is_number() ? "int_from_float" : "int_type";
  validation_error(errors, loc, type, value.is_string()
      ? "Input should be a valid integer, unable to parse string as an integer"
      : value.is_number() ? "Input should be a valid integer, got a number with a fractional part"
      : "Input should be a valid integer", value);
}
void check_list(Errors& errors, const json::Value& value, Location loc,
    const std::function<void(Errors&, const json::Value&, const Location&)>& item) {
  if (!value.is_array()) {
    validation_error(errors, loc, "list_type", "Input should be a valid list", value);
    return;
  }
  for (std::size_t i = 0; i < value.array().size(); ++i) {
    auto indexed = loc; indexed.push_back(std::to_string(i));
    item(errors, value.array()[i], indexed);
  }
}
void check_string(Errors& errors, const json::Value& value, const Location& loc) {
  if (!value.is_string()) validation_error(errors, loc, "string_type", "Input should be a valid string", value);
}
using Check = std::function<void(Errors&, const json::Value&, const Location&)>;
struct Field {
  std::string_view name;
  Check check;
  bool required = false, nullable = true;
};
void check_model(Errors& errors, const json::Value& value, const Location& loc,
    std::initializer_list<Field> fields, std::string_view missing_input = {}) {
  if (!value.is_object()) {
    validation_error(errors, loc, "model_attributes_type",
        "Input should be a valid dictionary or object to extract fields from", value);
    return;
  }
  for (const auto& field : fields) {
    auto indexed = loc; indexed.push_back(python_string(field.name));
    const auto it = value.object().find(field.name);
    if (it == value.object().end()) {
      if (field.required) validation_error(errors, indexed, "missing", "Field required", value, {}, missing_input);
    } else if (!field.nullable || !it->second.is_null()) field.check(errors, it->second, indexed);
  }
}
Check list_of(Check check) {
  return [check](Errors& errors, const json::Value& value, const Location& loc) {
    check_list(errors, value, loc, check);
  };
}
Check alternatives(std::initializer_list<std::pair<std::string_view, Check>> branches) {
  const std::vector<std::pair<std::string_view, Check>> checks(branches);
  return [checks](Errors& errors, const json::Value& value, const Location& loc) {
    Errors combined;
    for (const auto& [name, check] : checks) {
      Errors branch_errors;
      auto branch = loc; branch.push_back(python_string(name));
      check(branch_errors, value, branch);
      if (branch_errors.empty()) return;
      combined.insert(combined.end(), branch_errors.begin(), branch_errors.end());
    }
    errors.insert(errors.end(), combined.begin(), combined.end());
  };
}
Check literal(std::initializer_list<std::string_view> options) {
  std::vector<std::string_view> values(options);
  return [values](Errors& errors, const json::Value& value, const Location& loc) {
    if (value.is_string() && std::find(values.begin(), values.end(), value.string()) != values.end()) return;
    std::string expected;
    for (std::size_t i = 0; i < values.size(); ++i) {
      if (i) expected += i + 1 == values.size() ? " or " : ", ";
      expected += python_string(values[i]);
    }
    validation_error(errors, loc, "literal_error", "Input should be " + expected, value,
        "{'expected': " + python_string(expected) + '}');
  };
}
void check_dict(Errors& errors, const json::Value& value, const Location& loc) {
  if (!value.is_object()) validation_error(errors, loc, "dict_type", "Input should be a valid dictionary", value);
}
void check_function(Errors& errors, const json::Value& value, const Location& loc) {
  // Key-order capture runs before field validation, including for missing-field
  // errors; its synthetic input field stays last.
  std::string input;
  if (value.is_object()) {
    std::string keys = "[";
    for (const auto& [key, item] : value.object()) {
      if (keys.size() > 1) keys += ", ";
      keys += python_string(key);
    }
    keys += ']';
    input = "{";
    for (const auto& [key, item] : value.object()) {
      if (input.size() > 1) input += ", ";
      input += python_string(key) + ": " + (key == "key_order" ? keys : python_repr(item));
    }
    if (!value.object().contains("key_order")) {
      if (input.size() > 1) input += ", ";
      input += "'key_order': " + keys;
    }
    input += '}';
  }
  check_model(errors, value, loc, {
      {"description", check_string}, {"name", check_string, true, false},
      {"strict", check_bool}, {"defer_loading", check_bool}}, input);
}
void check_tool(Errors& errors, const json::Value& value, const Location& loc) {
  check_model(errors, value, loc, {{"type", check_string, false, false},
      {"function", check_function, true, false}, {"defer_loading", check_bool}});
}
void check_tool_choice(Errors& errors, const json::Value& value, const Location& loc) {
  static const auto check = alternatives({{"ToolChoice", [](Errors& errors, const json::Value& value, const Location& loc) {
    check_model(errors, value, loc, {{"function", [](Errors& errors, const json::Value& value, const Location& loc) {
      check_model(errors, value, loc, {{"name", check_string}});
    }, true, false}, {"type", literal({"function"}), false, false}});
  }}, {"literal['auto','required','none']", literal({"auto", "required", "none"})}});
  check(errors, value, loc);
}
void value_error(Errors& errors, const json::Value& value, const Location& loc, std::string_view message) {
  validation_error(errors, loc, "value_error", "Value error, " + std::string(message), value,
      "{'error': ValueError(" + python_string(message) + ")}");
}
std::optional<double> check_float(Errors& errors, const json::Value& value, const Location& loc) {
  double number = 0;
  bool parsed = value.is_number() || value.is_boolean();
  if (parsed) number = value.is_boolean() ? value.boolean() : value.number();
  else if (value.is_string()) {
    auto text = value.string();
    static const std::regex floating(R"(^\s*[+-]?(?:(?:[0-9](?:_?[0-9])*)(?:\.(?:[0-9](?:_?[0-9])*)?)?|\.(?:[0-9](?:_?[0-9])*))(?:[eE][+-]?[0-9](?:_?[0-9])*)?\s*$)", std::regex::icase);
    std::string lower = text;
    for (auto& c : lower) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (lower.find("nan") != lower.npos || lower.find("inf") != lower.npos || std::regex_match(text, floating)) {
      text.erase(std::remove(text.begin(), text.end(), '_'), text.end());
      char* end = nullptr;
      number = std::strtod(text.c_str(), &end);
      parsed = end != text.c_str() && text.find_first_not_of(" \t\r\n", end - text.c_str()) == text.npos;
    }
  }
  if (!parsed) validation_error(errors, loc, value.is_string() ? "float_parsing" : "float_type",
      value.is_string() ? "Input should be a valid number, unable to parse string as a number"
                        : "Input should be a valid number", value);
  else if (!std::isfinite(number)) validation_error(errors, loc, "finite_number", "Input should be a finite number", value);
  else return number;
  return {};
}
void check_positive_float(Errors& errors, const json::Value& value, const Location& loc) {
  if (const auto number = check_float(errors, value, loc); number && *number <= 0)
    validation_error(errors, loc, "greater_than", "Input should be greater than 0", value, "{'gt': 0.0}");
}
void check_positive_int(Errors& errors, const json::Value& value, const Location& loc) {
  const auto before = errors.size();
  check_int(errors, value, loc);
  if (errors.size() != before) return;
  double number = 0;
  if (value.is_string()) {
    auto text = value.string(); text.erase(std::remove(text.begin(), text.end(), '_'), text.end());
    number = std::strtod(text.c_str(), nullptr);
  } else number = value.is_boolean() ? value.boolean() : value.number();
  if (number <= 0) validation_error(errors, loc, "greater_than", "Input should be greater than 0", value, "{'gt': 0}");
}
void check_content_hash(Errors& errors, const json::Value& value, const Location& loc) {
  const auto before = errors.size();
  check_string(errors, value, loc);
  if (errors.size() != before) return;
  const auto& text = value.string();
  if (!text.starts_with("sha256:")) value_error(errors, value, loc, "content_hash must use the form 'sha256:<64 hex digits>'");
  else if (text.size() != 71) value_error(errors, value, loc, "content_hash must contain exactly 64 SHA-256 hex digits");
  else {
    bool half_byte = false;
    for (unsigned char c : std::string_view(text).substr(7)) {
      if (!half_byte && (c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f')) continue;
      if (!std::isxdigit(c)) {
        value_error(errors, value, loc, "content_hash contains non-hexadecimal characters"); return;
      }
      half_byte = !half_byte;
    }
    if (half_byte) value_error(errors, value, loc, "content_hash contains non-hexadecimal characters");
  }
}
void check_tool_call(Errors& errors, const json::Value& value, const Location& loc) {
  check_model(errors, value, loc, {{"id", check_string}, {"index", check_int},
      {"type", literal({"function"}), false, false},
      {"function", [](Errors& errors, const json::Value& value, const Location& loc) {
        check_model(errors, value, loc, {{"name", check_string},
            {"arguments", alternatives({{"str", check_string}, {"dict[str,any]", check_dict}})}});
      }, true, false}});
}
void check_content_part(Errors& errors, const json::Value& value, const Location& loc) {
  static const auto check = alternatives({
      {"ChatCompletionMessageContentTextPart", [](Errors& errors, const json::Value& value, const Location& loc) {
        check_model(errors, value, loc, {{"type", literal({"text"}), true, false}, {"text", check_string, true, false}});
      }},
      {"function-after[validate_payload(), ChatCompletionMessageContentThinkingPart]", [](Errors& errors, const json::Value& value, const Location& loc) {
        const auto before = errors.size();
        check_model(errors, value, loc, {{"type", literal({"thinking", "reasoning"}), true, false},
            {"thinking", check_string}, {"text", check_string}});
        if (errors.size() != before) return;
        const auto supplied = [&](std::string_view name) {
          const auto it = value.object().find(name);
          return it != value.object().end() && !it->second.is_null();
        };
        if (supplied("thinking") == supplied("text"))
          value_error(errors, value, loc, "thinking parts require exactly one of 'thinking' or 'text'");
      }},
      {"ChatCompletionMessageContentImagePart", [](Errors& errors, const json::Value& value, const Location& loc) {
        check_model(errors, value, loc, {{"type", literal({"image_url"}), true, false},
            {"image_url", [](Errors& errors, const json::Value& value, const Location& loc) {
              // A string is the URL itself.
              if (value.is_string()) return;
              check_model(errors, value, loc, {{"url", check_string, true, false},
                  {"detail", [](Errors& errors, const json::Value& value, const Location& loc) {
                    if (value.is_string() && value.string() == "default") return;
                    literal({"auto", "low", "high"})(errors, value, loc);
                  }}, {"max_dynamic_patch", check_int}, {"min_dynamic_patch", check_int},
                  {"max_long_side_pixel", check_int}, {"content_hash", check_content_hash}});
            }, true, false}, {"modalities", literal({"image", "multi-images", "video"})}});
      }},
      {"ChatCompletionMessageContentVideoPart", [](Errors& errors, const json::Value& value, const Location& loc) {
        check_model(errors, value, loc, {{"type", literal({"video_url"}), true, false},
            {"video_url", [](Errors& errors, const json::Value& value, const Location& loc) {
              check_model(errors, value, loc, {{"url", check_string, true, false},
                  {"max_dynamic_patch", check_int}, {"min_dynamic_patch", check_int},
                  {"fps", check_positive_float}, {"max_frames", check_positive_int},
                  {"max_tokens_per_frame", check_positive_int},
                  {"max_image_tokens", check_positive_int}, {"max_long_side_pixel", check_int}});
            }, true, false}});
      }},
      {"function-after[_to_audio_url_part(), union[ChatCompletionMessageContentAudioURLPart,ChatCompletionMessageContentAudioInlinePart]]",
          alternatives({{"ChatCompletionMessageContentAudioURLPart", [](Errors& errors, const json::Value& value, const Location& loc) {
            check_model(errors, value, loc, {{"type", literal({"audio_url"}), true, false},
                {"audio_url", [](Errors& errors, const json::Value& value, const Location& loc) {
                  check_model(errors, value, loc, {{"url", check_string, true, false}});
                }, true, false}});
          }}, {"ChatCompletionMessageContentAudioInlinePart", [](Errors& errors, const json::Value& value, const Location& loc) {
            check_model(errors, value, loc, {{"type", literal({"input_audio"}), true, false},
                {"input_audio", [](Errors& errors, const json::Value& value, const Location& loc) {
                  check_model(errors, value, loc, {{"data", check_string, true, false},
                      {"format", literal({"wav", "mp3"}), true, false}});
                }, true, false}});
          }}})},
      {"ChatCompletionMessageContentToolReferenceBlock", [](Errors& errors, const json::Value& value, const Location& loc) {
        check_model(errors, value, loc, {{"type", literal({"tool_reference"}), true, false},
            {"name", check_string, true, false}});
      }}});
  check(errors, value, loc);
}
void check_message_content(Errors& errors, const json::Value& value, const Location& loc) {
  static const auto check = alternatives({{"str", check_string},
      {"list[union[ChatCompletionMessageContentTextPart,function-after[validate_payload(), ChatCompletionMessageContentThinkingPart],ChatCompletionMessageContentImagePart,ChatCompletionMessageContentVideoPart,function-after[_to_audio_url_part(), union[ChatCompletionMessageContentAudioURLPart,ChatCompletionMessageContentAudioInlinePart]],ChatCompletionMessageContentToolReferenceBlock]]", list_of(check_content_part)}});
  check(errors, value, loc);
}
void check_message(Errors& errors, const json::Value& value, const Location& loc) {
  static const auto check = alternatives({
      {"function-after[validate_thinking_parts_role(), function-after[validate_assistant_tool_call_names(), ChatCompletionMessageGenericParam]]", [](Errors& errors, const json::Value& value, const Location& loc) {
        const auto before = errors.size();
        check_model(errors, value, loc, {{"role", [](Errors& errors, const json::Value& value, const Location& loc) {
          if (!value.is_string()) { value_error(errors, value, loc, "'role' must be a string"); return; }
          auto role = value.string();
          for (auto& c : role) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
          for (const auto allowed : {"system", "assistant", "tool", "function", "developer", "latest_reminder", "root"})
            if (role == allowed) return;
          value_error(errors, value, loc, "'role' must be one of 'system', 'assistant', 'tool', 'function', 'developer', 'latest_reminder', 'root' (case-insensitive).");
        }, true, false}, {"content", check_message_content}, {"tool_call_id", check_string},
            {"name", check_string}, {"phase", literal({"commentary", "final_answer"})},
            {"reasoning_content", check_string}, {"tool_calls", list_of(check_tool_call)},
            {"tools", list_of(check_tool)}, {"prefix", check_bool}});
        if (errors.size() != before) return;
        auto role = value.at("role").string();
        for (auto& c : role) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (role == "assistant") {
          // validate_assistant_tool_call_names: request history must name
          // each call so the chat template can render it.
          const auto calls = value.object().find("tool_calls");
          if (calls == value.object().end() || !calls->second.is_array()) return;
          for (std::size_t index = 0; index < calls->second.array().size(); ++index) {
            const auto& function = calls->second.array()[index].at("function").object();
            const auto name = function.find("name");
            if (name == function.end() || !name->second.is_string() || name->second.string().empty()) {
              value_error(errors, value, loc,
                  "tool_calls[" + std::to_string(index) + "]: 'function.name' is required");
              return;
            }
          }
          return;
        }
        const auto it = value.object().find("content");
        if (it != value.object().end() && it->second.is_array())
          for (const auto& part : it->second.array())
            if (part.at("type").string() == "thinking" || part.at("type").string() == "reasoning") {
              value_error(errors, value, loc, "thinking content parts are only valid in assistant messages"); return;
            }
      }},
      {"function-after[validate_thinking_parts_role(), ChatCompletionMessageUserParam]", [](Errors& errors, const json::Value& value, const Location& loc) {
        const auto before = errors.size();
        check_model(errors, value, loc, {{"role", literal({"user"}), true, false},
            {"content", check_message_content, true, false}});
        if (errors.size() != before || !value.at("content").is_array()) return;
        for (const auto& part : value.at("content").array())
          if (part.at("type").string() == "thinking" || part.at("type").string() == "reasoning") {
            value_error(errors, value, loc, "thinking content parts are only valid in assistant messages"); return;
          }
      }}});
  check(errors, value, loc);
}
void check_reasoning_effort(Errors& errors, const json::Value& value, const Location& loc) {
  static const auto check = alternatives({
      {"literal['none','minimal','low','medium','high','xhigh','ultra','max']",
          literal({"none", "minimal", "low", "medium", "high", "xhigh", "ultra", "max"})},
      {"constrained-float", [](Errors& errors, const json::Value& value, const Location& loc) {
        const auto number = check_float(errors, value, loc);
        if (!number) return;
        if (*number > .99) validation_error(errors, loc, "less_than_equal", "Input should be less than or equal to 0.99", value, "{'le': 0.99}");
        else if (*number < 0) validation_error(errors, loc, "greater_than_equal", "Input should be greater than or equal to 0", value, "{'ge': 0.0}");
      }}});
  check(errors, value, loc);
}
void validate_request(const json::Value& request, bool tokenize) {
  Errors errors;
  if (request.is_null()) validation_error(errors, {}, "missing", "Field required", request);
  else if (!request.is_object()) validation_error(errors, {}, "model_attributes_type",
      "Input should be a valid dictionary or object to extract fields from", request);
  else {
    const auto field = [&](std::string_view key, bool nullable, const auto& check) {
      const auto it = request.object().find(key);
      if (it != request.object().end() && !(nullable && it->second.is_null()))
        check(errors, it->second, Location{python_string(key)});
    };
    field("model", false, check_string);
    if (tokenize) {
      field("prompt", true, [](Errors& errors, const json::Value& value, Location loc) {
        if (value.is_string()) return;
        Errors alternatives;
        auto branch = loc; branch.push_back("'str'");
        check_string(alternatives, value, branch);
        branch.back() = "'list[str]'";
        const auto before = alternatives.size();
        check_list(alternatives, value, branch, check_string);
        if (alternatives.size() != before) errors.insert(errors.end(), alternatives.begin(), alternatives.end());
      });
      field("messages", true, list_of(check_message));
      field("tools", true, list_of(check_tool));
      field("tool_choice", true, check_tool_choice);
      field("reasoning_effort", true, check_reasoning_effort);
      field("continue_final_message", false, check_bool);
      field("chat_template_kwargs", true, check_dict);
      field("add_special_tokens", false, check_bool);
      field("add_generation_prompt", true, check_bool);
      if (errors.empty()) {
        const auto supplied = [&](std::string_view key) {
          const auto it = request.object().find(key);
          return it != request.object().end() && !it->second.is_null();
        };
        if (supplied("prompt") == supplied("messages")) {
          const std::string message = "Exactly one of 'prompt' or 'messages' must be provided.";
          validation_error(errors, {}, "value_error", "Value error, " + message, request,
              "{'error': ValueError(" + python_string(message) + ")}");
        }
      }
    } else {
      const auto tokens = request.object().find("tokens");
      if (tokens == request.object().end()) validation_error(errors, {"'tokens'"}, "missing", "Field required", request);
      else {
        Errors flat, batch;
        check_list(flat, tokens->second, {"'tokens'", "'list[int]'"}, check_int);
        check_list(batch, tokens->second, {"'tokens'", "'list[list[int]]'"},
            [](Errors& errors, const json::Value& value, const Location& loc) { check_list(errors, value, loc, check_int); });
        if (!flat.empty() && !batch.empty()) {
          errors.insert(errors.end(), flat.begin(), flat.end());
          errors.insert(errors.end(), batch.begin(), batch.end());
        }
      }
      field("skip_special_tokens", false, check_bool);
    }
  }
  if (errors.empty()) return;
  std::string message = std::to_string(errors.size()) + " validation error" + (errors.size() == 1 ? ":" : "s:");
  std::string list = "[";
  for (const auto& error : errors) {
    message += "\n  " + error;
    if (list.size() > 1) list += ", ";
    list += error;
  }
  message += std::string("\n\n  Endpoint: POST /v1/") + (tokenize ? "tokenize" : "detokenize") + " " + list + ']';
  throw ServingTokenizeError(400, "Bad Request", std::move(message));
}

const json::Value* member(const json::Value& request, std::string_view name) {
  const auto found = request.object().find(name);
  return found == request.object().end() || found->second.is_null() ? nullptr : &found->second;
}

bool flag(const json::Value& request, std::string_view name, bool fallback) {
  const auto* value = member(request, name);
  if (!value) return fallback;
  if (value->is_boolean()) return value->boolean();
  // Pydantic's non-strict bool accepts 0/1 and these spellings.
  if (value->is_number() && (value->number() == 0 || value->number() == 1))
    return value->number() != 0;
  if (value->is_string()) {
    auto text = value->string();
    for (char& c : text) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (text == "true" || text == "1" || text == "on" || text == "yes" || text == "y" || text == "t") return true;
    if (text == "false" || text == "0" || text == "off" || text == "no" || text == "n" || text == "f") return false;
  }
  throw ServingTokenizeError(400, "BadRequestError", std::string(name) + " must be a boolean");
}

std::string token_array(const std::vector<std::uint32_t>& ids) {
  std::string out = "[";
  for (const auto id : ids) {
    if (out.size() > 1) out += ',';
    out += std::to_string(id);
  }
  return out + ']';
}
} // namespace

json::Value parse_tokenize_body(std::string_view body, bool tokenize) {
  if (body.empty()) return json::Value();
  try {
    return json::Parser(body, true).parse();
  } catch (const json::ParseError& error) {
    Errors errors;
    validation_error(errors, {std::to_string(error.position)}, "json_invalid",
        "JSON decode error", json::Value(json::Value::Object{}),
        "{'error': " + python_string(error.message) + "}");
    const auto& detail = errors.front();
    throw ServingTokenizeError(400, "Bad Request", "1 validation error:\n  " + detail +
        "\n\n  Endpoint: POST /v1/" + (tokenize ? "tokenize" : "detokenize") + " [" + detail + "]");
  }
}

json::Value normalize_tokenize_chat_request(const json::Value& request) {
  auto normalized = request.object();
  for (const auto name : {"add_generation_prompt", "add_special_tokens", "continue_final_message"})
    if (member(request, name))
      normalized[name] = json::Value(flag(request, name, false));
  if (const auto* messages = member(request, "messages")) {
    json::Value::Array values;
    for (const auto& message : messages->array()) {
      auto fields = message.object();
      auto role = fields.at("role").string();
      for (char& c : role) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
      fields["role"] = json::Value(std::move(role));
      values.emplace_back(std::move(fields));
    }
    normalized["messages"] = json::Value(std::move(values));
  }
  return json::Value(std::move(normalized));
}

OpenAIServingTokenize::OpenAIServingTokenize(const Tokenizer& tokenizer,
    const std::filesystem::path& model_directory, std::int64_t context_length,
    std::int64_t vocab_size)
    : tokenizer_(tokenizer), vocab_size_(vocab_size) {
  std::ifstream input(model_directory / "tokenizer_config.json");
  if (!input) return;
  const auto config = json::parse(std::string(std::istreambuf_iterator<char>(input), {}));
  if (const auto* length = member(config, "model_max_length")) {
    // HF's VERY_LARGE_INTEGER sentinel exceeds ORJSON's integer range; the
    // resolved model context length is substituted in that case.
    if (!length->is_integer_literal())
      throw std::invalid_argument("tokenizer model_max_length must be an integer");
    const auto literal = length->integer_literal();
    std::uint64_t positive;
    const auto parsed = std::from_chars(literal.data(), literal.data() + literal.size(), positive);
    max_model_len_ = length->is_integer() || parsed.ec == std::errc{}
        ? literal : std::to_string(context_length);
  }
}

std::string OpenAIServingTokenize::tokenize(const json::Value& request,
                                           const ChatTokenizer& chat_tokenize) const try {
  validate_request(request, true);
  const auto* prompt = member(request, "prompt");
  const auto* messages = member(request, "messages");
  if ((prompt == nullptr) == (messages == nullptr))
    throw std::invalid_argument("Exactly one of 'prompt' or 'messages' must be provided.");
  std::string tokens, count;
  if (messages) {
    const auto ids = chat_tokenize(request);
    tokens = token_array(ids);
    count = std::to_string(ids.size());
  } else if (prompt->is_string()) {
    const auto ids = tokenizer_.encode(prompt->string(), flag(request, "add_special_tokens", true));
    tokens = token_array(ids);
    count = std::to_string(ids.size());
  } else if (prompt->is_array()) {
    tokens = "[";
    count = "[";
    for (const auto& text : prompt->array()) {
      if (!text.is_string()) throw std::invalid_argument("prompt must be a string or list of strings");
      const auto ids = tokenizer_.encode(text.string(), flag(request, "add_special_tokens", true));
      if (tokens.size() > 1) { tokens += ','; count += ','; }
      tokens += token_array(ids);
      count += std::to_string(ids.size());
    }
    tokens += ']';
    count += ']';
  } else {
    throw std::invalid_argument("prompt must be a string or list of strings");
  }
  return "{\"tokens\":" + tokens + ",\"count\":" + count +
         ",\"max_model_len\":" + max_model_len_ + '}';
} catch (const ServingTokenizeError&) {
  throw;
} catch (const std::invalid_argument& error) {
  throw ServingTokenizeError(400, "BadRequestError", error.what());
} catch (const std::exception& error) {
  throw ServingTokenizeError(500, "InternalServerError",
      "Internal server error during tokenization: " + std::string(error.what()));
}

std::string OpenAIServingTokenize::detokenize(const json::Value& request) const try {
  validate_request(request, false);
  const auto* tokens = member(request, "tokens");
  if (!tokens || !tokens->is_array())
    throw ServingTokenizeError(400, "BadRequestError",
        "tokens must be a list of integers or list of lists of integers");
  const bool skip = flag(request, "skip_special_tokens", true);
  const auto decode = [&](const json::Value& list) {
    if (!list.is_array())
      throw ServingTokenizeError(400, "BadRequestError", "tokens must be a list of integers");
    // Pydantic's lax int, kept as Python's exact decimal text (str(int)) so
    // out-of-range IDs, however large, are reported digit for digit.
    std::vector<std::string> numbers;
    for (const auto& value : list.array()) {
      std::string number;
      try {
        if (value.is_boolean()) number = value.boolean() ? "1" : "0";
        else if (value.is_string()) {
          // Pydantic's non-strict int permits integral decimal strings,
          // surrounding whitespace and underscores as well as JSON integers.
          number = value.string();
          const auto begin = number.find_first_not_of(" \t\r\n");
          if (begin == number.npos) throw std::invalid_argument("integer");
          number = number.substr(begin, number.find_last_not_of(" \t\r\n") - begin + 1);
          std::size_t pos = number[0] == '+' || number[0] == '-' ? 1 : 0;
          bool digit = false;
          for (; pos < number.size() && number[pos] != '.'; ++pos) {
            const char c = number[pos];
            if (c >= '0' && c <= '9') digit = true;
            else if (c != '_' || pos == 0 || pos + 1 == number.size() ||
                     number[pos - 1] < '0' || number[pos - 1] > '9' ||
                     number[pos + 1] < '0' || number[pos + 1] > '9')
              throw std::invalid_argument("integer");
          }
          if (!digit) throw std::invalid_argument("integer");
          const auto fraction = pos;
          if (pos < number.size()) {
            if (++pos == number.size()) throw std::invalid_argument("integer");
            for (; pos < number.size(); ++pos)
              if (number[pos] != '0') throw std::invalid_argument("integer");
          }
          number.erase(fraction);
          number.erase(std::remove(number.begin(), number.end(), '_'), number.end());
        } else if (value.is_integer_literal()) number = value.integer_literal();
        else if (value.is_number() && std::isfinite(value.number()) &&
                 std::trunc(value.number()) == value.number()) {
          // int(float): the double's exact integral value.
          char buffer[512];
          std::snprintf(buffer, sizeof(buffer), "%.0f", value.number());
          number = buffer;
        } else throw std::invalid_argument("integer");
      } catch (...) {
        throw ServingTokenizeError(400, "BadRequestError", "Invalid input: 'tokens' must be a list of integers.");
      }
      const bool negative = number[0] == '-';
      const auto first = number.find_first_not_of("+-0");
      number = first == number.npos ? "0" : (negative ? "-" : "") + number.substr(first);
      numbers.push_back(std::move(number));
    }
    // The out-of-vocabulary check runs on the whole list before
    // tokenizer.decode.
    for (const auto& number : numbers) {
      std::uint64_t id = 0;
      const bool in_range = number[0] != '-' &&
          std::from_chars(number.data(), number.data() + number.size(), id).ec == std::errc{} &&
          (vocab_size_ <= 0 || id < static_cast<std::uint64_t>(vocab_size_));
      if (!in_range)
        throw ServingTokenizeError(400, "BadRequestError", "Invalid input: token id " + number +
            " is out of vocabulary; valid range is [0, " + std::to_string(vocab_size_) + ").");
    }
    std::vector<std::uint32_t> ids;
    for (const auto& number : numbers) {
      // Without a known vocabulary size, tokenizers' own conversions bound the IDs.
      std::int64_t id = 0;
      if (std::from_chars(number.data(), number.data() + number.size(), id).ec != std::errc{})
        throw std::overflow_error("Python int too large to convert to C long");
      if (id > std::numeric_limits<std::uint32_t>::max())
        throw std::overflow_error("out of range integral type conversion attempted");
      // Tokenizer::decode omits IDs absent from the vocabulary.
      ids.push_back(static_cast<std::uint32_t>(id));
    }
    return '"' + json_escape(tokenizer_.decode(ids, skip)) + '"';
  };
  std::string text;
  if (!tokens->array().empty() && tokens->array().front().is_array()) {
    text = "[";
    for (const auto& list : tokens->array()) {
      if (text.size() > 1) text += ',';
      text += decode(list);
    }
    text += ']';
  } else text = decode(*tokens);
  return "{\"text\":" + text + '}';
} catch (const ServingTokenizeError&) {
  throw;
} catch (const std::exception& error) {
  std::string message = error.what();
  std::string lower = message;
  for (auto& c : lower) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  if (lower.find("decode") != lower.npos)
    throw ServingTokenizeError(400, "DecodeError",
        "Error decoding tokens: " + message + ". Input tokens might be invalid for the model.");
  throw ServingTokenizeError(500, "InternalServerError",
      "Internal server error during detokenization: " + message);
}
} // namespace qvac_grid
