#pragma once

// JSON helpers for the OpenAI-compatible frontend and the serving adapters:
// reading request members in their raw (key) order, Python-compatible
// serialization, and JSON escaping of lossily decoded text.

#include "qvac_grid/utils/json.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace qvac_grid::http_json {

// Length of the well-formed UTF-8 sequence at `text[at]`, or 0 when it is
// ill-formed; `consumed` is then the maximal subpart to replace (at least 1).
inline std::size_t utf8_sequence(std::string_view text, std::size_t at, std::size_t &consumed) {
  const auto byte = [&](std::size_t i) { return static_cast<unsigned char>(text[i]); };
  const unsigned char first = byte(at);
  consumed = 1;
  if (first < 0x80) return 1;
  std::size_t width = 0;
  unsigned char low = 0x80, high = 0xbf;
  if (first >= 0xc2 && first <= 0xdf) width = 2;
  else if (first >= 0xe0 && first <= 0xef) {
    width = 3;
    if (first == 0xe0) low = 0xa0;
    if (first == 0xed) high = 0x9f;
  } else if (first >= 0xf0 && first <= 0xf4) {
    width = 4;
    if (first == 0xf0) low = 0x90;
    if (first == 0xf4) high = 0x8f;
  } else {
    return 0;
  }
  for (std::size_t offset = 1; offset < width; ++offset) {
    if (at + offset >= text.size()) return 0;
    const unsigned char next = byte(at + offset);
    if (next < low || next > high) return 0;
    low = 0x80, high = 0xbf;
    consumed = offset + 1;
  }
  return width;
}

// Lossy UTF-8 decoding (from_utf8_lossy semantics): each maximal ill-formed
// UTF-8 subpart becomes U+FFFD. A response that ends inside a multi-byte
// character, or a logprob token that is part of one, reaches the client as the
// replacement character, never as invalid JSON.
inline std::string utf8_lossy(std::string_view input) {
  std::string output;
  output.reserve(input.size());
  for (std::size_t at = 0; at < input.size();) {
    std::size_t consumed = 0;
    if (const std::size_t width = utf8_sequence(input, at, consumed)) {
      output.append(input.substr(at, width));
      at += width;
    } else {
      output += "\xEF\xBF\xBD";
      at += consumed;
    }
  }
  return output;
}

inline std::string json_escape(std::string_view raw) {
  constexpr char kHex[] = "0123456789abcdef";
  const std::string input = utf8_lossy(raw);
  std::string output;
  for (const unsigned char value : input) {
    switch (value) {
    case '"':
      output += "\\\"";
      break;
    case '\\':
      output += "\\\\";
      break;
    case '\b':
      output += "\\b";
      break;
    case '\f':
      output += "\\f";
      break;
    case '\n':
      output += "\\n";
      break;
    case '\r':
      output += "\\r";
      break;
    case '\t':
      output += "\\t";
      break;
    default:
      if (value < 0x20U) {
        output += "\\u00";
        output.push_back(kHex[value >> 4U]);
        output.push_back(kHex[value & 15U]);
      } else
        output.push_back(static_cast<char>(value));
    }
  }
  return output;
}

inline std::string serialize_json(const qvac_grid::json::Value &value,
                           bool python_spacing = false) {
  if (value.is_null())
    return "null";
  if (value.is_boolean())
    return value.boolean() ? "true" : "false";
  if (value.is_integer())
    return std::to_string(value.integer());
  if (value.is_number()) {
    char buffer[64];
    const auto [end, error] =
        std::to_chars(buffer, buffer + sizeof(buffer), value.number());
    if (error != std::errc{})
      throw std::runtime_error("Could not serialize JSON number");
    return std::string(buffer, end);
  }
  if (value.is_string())
    return "\"" + json_escape(value.string()) + "\"";
  if (value.is_array()) {
    std::string output = "[";
    for (const auto &item : value.array()) {
      if (output.size() != 1)
        output += python_spacing ? ", " : ",";
      output += serialize_json(item, python_spacing);
    }
    return output + ']';
  }
  std::string output = "{";
  for (const auto &[key, item] : value.object()) {
    if (output.size() != 1)
      output += python_spacing ? ", " : ",";
    output += "\"" + json_escape(key) +
              (python_spacing ? "\": " : "\":") +
              serialize_json(item, python_spacing);
  }
  return output + '}';
}

inline std::size_t skip_raw_json_space(std::string_view input, std::size_t position) {
  while (position < input.size() &&
         (input[position] == ' ' || input[position] == '\t' ||
          input[position] == '\r' || input[position] == '\n'))
    ++position;
  return position;
}

inline std::size_t raw_json_value_end(std::string_view input, std::size_t position) {
  position = skip_raw_json_space(input, position);
  if (position >= input.size())
    throw std::invalid_argument("Unexpected end of tool JSON");
  if (input[position] == '"') {
    bool escaped = false;
    for (++position; position < input.size(); ++position) {
      if (escaped) { escaped = false; continue; }
      if (input[position] == '\\') { escaped = true; continue; }
      if (input[position] == '"') return position + 1;
    }
    throw std::invalid_argument("Unterminated tool JSON string");
  }
  if (input[position] == '{' || input[position] == '[') {
    const char close = input[position] == '{' ? '}' : ']';
    for (++position; position < input.size();) {
      position = skip_raw_json_space(input, position);
      if (position >= input.size()) break;
      if (input[position] == close) return position + 1;
      if (input[position] == ',' || input[position] == ':') {
        ++position;
      } else {
        position = raw_json_value_end(input, position);
      }
    }
    throw std::invalid_argument("Unterminated tool JSON container");
  }
  const std::size_t begin = position;
  while (position < input.size() && input[position] != ',' &&
         input[position] != '}' && input[position] != ']' &&
         input[position] != ' ' && input[position] != '\t' &&
         input[position] != '\r' && input[position] != '\n')
    ++position;
  // A mismatched container delimiter is not a scalar. Returning the same
  // position makes the enclosing raw container scanner loop forever.
  if (position == begin)
    throw std::invalid_argument("Unexpected tool JSON delimiter");
  return position;
}

inline std::optional<std::string_view> raw_json_member(
    std::string_view object, std::string_view member) {
  std::size_t position = skip_raw_json_space(object, 0);
  if (position >= object.size() || object[position++] != '{')
    throw std::invalid_argument("Expected tool JSON object");
  while ((position = skip_raw_json_space(object, position)) < object.size() &&
         object[position] != '}') {
    const std::size_t key_begin = position;
    position = raw_json_value_end(object, position);
    const std::string key =
        qvac_grid::json::parse(object.substr(key_begin, position - key_begin)).string();
    position = skip_raw_json_space(object, position);
    if (position >= object.size() || object[position++] != ':')
      throw std::invalid_argument("Expected tool JSON member separator");
    const std::size_t value_begin = skip_raw_json_space(object, position);
    const std::size_t value_end = raw_json_value_end(object, value_begin);
    if (key == member)
      return object.substr(value_begin, value_end - value_begin);
    position = skip_raw_json_space(object, value_end);
    if (position < object.size() && object[position] == ',') ++position;
  }
  return std::nullopt;
}

inline std::vector<std::string_view> raw_json_array(std::string_view array) {
  std::size_t position = skip_raw_json_space(array, 0);
  if (position >= array.size() || array[position++] != '[')
    throw std::invalid_argument("Expected tool JSON array");
  std::vector<std::string_view> values;
  while ((position = skip_raw_json_space(array, position)) < array.size() &&
         array[position] != ']') {
    const std::size_t end = raw_json_value_end(array, position);
    values.push_back(array.substr(position, end - position));
    position = skip_raw_json_space(array, end);
    if (position < array.size() && array[position] == ',') ++position;
  }
  return values;
}

inline const qvac_grid::json::Value *optional(const qvac_grid::json::Value::Object &object,
                                 std::string_view key) {
  const auto found = object.find(key);
  return found == object.end() ? nullptr : &found->second;
}

inline bool optional_bool(const qvac_grid::json::Value::Object &object, std::string_view key,
                   bool fallback) {
  const auto *value = optional(object, key);
  return value == nullptr ? fallback : value->boolean();
}

inline bool json_truthy(const qvac_grid::json::Value &value) {
  if (value.is_null())
    return false;
  if (value.is_boolean())
    return value.boolean();
  if (value.is_number())
    return value.number() != 0.0;
  if (value.is_string())
    return !value.string().empty();
  if (value.is_array())
    return !value.array().empty();
  return !value.object().empty();
}

inline std::string lowercase_ascii(std::string text) {
  std::transform(text.begin(), text.end(), text.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  return text;
}

}  // namespace qvac_grid::http_json
