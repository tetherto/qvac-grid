// DeepSeek V4 chat prompt rendering through deepseek-recipe 0.2.0 (see
// include/qvac_grid/models/deepseek_v4/deepseek_recipe.h).
//
// The deepseek_recipe:: functions port deepseek-recipe 0.2.0,
// Copyright (c) 2026 DeepSeek, MIT License
// (kernels/licenses/deepseek-recipe.txt).

#include "qvac_grid/models/deepseek_v4/deepseek_recipe.h"

#include "qvac_grid/entrypoints/http_serving.h"
#include "qvac_grid/utils/python_json.h"

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <set>

namespace qvac_grid::deepseek_recipe {

// --- Json ------------------------------------------------------------------

Json Json::boolean(bool value) {
  Json json;
  json.kind_ = Kind::Bool;
  json.bool_ = value;
  return json;
}
Json Json::integer(std::int64_t value) {
  Json json;
  json.kind_ = Kind::Int;
  json.int_ = value;
  return json;
}
Json Json::unsigned_integer(std::uint64_t value) {
  Json json;
  json.kind_ = Kind::UInt;
  json.uint_ = value;
  return json;
}
Json Json::floating(double value) {
  Json json;
  json.kind_ = Kind::Float;
  json.float_ = value;
  return json;
}
Json Json::string(std::string value) {
  Json json;
  json.kind_ = Kind::String;
  json.string_ = std::move(value);
  return json;
}
Json Json::array(std::vector<Json> values) {
  Json json;
  json.kind_ = Kind::Array;
  json.array_ = std::move(values);
  return json;
}
Json Json::object(std::vector<Member> members) {
  Json json;
  json.kind_ = Kind::Object;
  json.object_ = std::move(members);
  return json;
}

namespace {
[[noreturn]] void wrong_kind(const char *expected) {
  throw std::logic_error(std::string("JSON value is not ") + expected);
}
}  // namespace

bool Json::as_bool() const {
  if (kind_ != Kind::Bool) wrong_kind("a boolean");
  return bool_;
}
std::int64_t Json::as_int() const {
  if (kind_ != Kind::Int) wrong_kind("an integer");
  return int_;
}
std::uint64_t Json::as_uint() const {
  if (kind_ != Kind::UInt) wrong_kind("an unsigned integer");
  return uint_;
}
double Json::as_float() const {
  if (kind_ == Kind::Int) return static_cast<double>(int_);
  if (kind_ == Kind::UInt) return static_cast<double>(uint_);
  if (kind_ != Kind::Float) wrong_kind("a number");
  return float_;
}
const std::string &Json::as_string() const {
  if (kind_ != Kind::String) wrong_kind("a string");
  return string_;
}
const std::vector<Json> &Json::as_array() const {
  if (kind_ != Kind::Array) wrong_kind("an array");
  return array_;
}
std::vector<Json> &Json::as_array() {
  if (kind_ != Kind::Array) wrong_kind("an array");
  return array_;
}
const std::vector<Json::Member> &Json::as_object() const {
  if (kind_ != Kind::Object) wrong_kind("an object");
  return object_;
}
std::vector<Json::Member> &Json::as_object() {
  if (kind_ != Kind::Object) wrong_kind("an object");
  return object_;
}
const Json *Json::find(std::string_view key) const {
  if (kind_ != Kind::Object) return nullptr;
  for (const auto &[name, value] : object_)
    if (name == key) return &value;
  return nullptr;
}
Json *Json::find(std::string_view key) {
  if (kind_ != Kind::Object) return nullptr;
  for (auto &[name, value] : object_)
    if (name == key) return &value;
  return nullptr;
}
void Json::set(std::string key, Json value) {
  if (kind_ != Kind::Object) wrong_kind("an object");
  if (Json *existing = find(key)) {
    *existing = std::move(value);
    return;
  }
  object_.emplace_back(std::move(key), std::move(value));
}
void Json::erase(std::string_view key) {
  if (kind_ != Kind::Object) wrong_kind("an object");
  object_.erase(std::remove_if(object_.begin(), object_.end(),
                               [&](const Member &member) { return member.first == key; }),
                object_.end());
}

namespace {

// json.loads (Python) and serde_json::from_str share the JSON grammar; they
// differ in how numbers are typed and in which strings they accept.
class Parser {
public:
  enum class Dialect { Python, Serde };
  Parser(std::string_view text, Dialect dialect) : text_(text), dialect_(dialect) {}

  Json parse_document() {
    skip_space();
    Json value = parse_value(0);
    skip_space();
    if (at_ != text_.size()) fail("trailing characters");
    return value;
  }

private:
  [[noreturn]] void fail(const std::string &what) const {
    throw std::invalid_argument("invalid JSON: " + what);
  }
  void skip_space() {
    while (at_ < text_.size() &&
           (text_[at_] == ' ' || text_[at_] == '\t' || text_[at_] == '\n' || text_[at_] == '\r'))
      ++at_;
  }
  bool consume(std::string_view literal) {
    if (text_.substr(at_, literal.size()) != literal) return false;
    at_ += literal.size();
    return true;
  }

  Json parse_value(int depth) {
    if (depth > 128) fail("recursion limit exceeded");
    if (at_ >= text_.size()) fail("EOF while parsing a value");
    const char c = text_[at_];
    if (c == '{') return parse_object(depth);
    if (c == '[') return parse_array(depth);
    if (c == '"') return Json::string(parse_string());
    if (consume("true")) return Json::boolean(true);
    if (consume("false")) return Json::boolean(false);
    if (consume("null")) return Json::null();
    if (dialect_ == Dialect::Python &&
        (consume("NaN") || consume("Infinity") || consume("-Infinity")))
      fail("non-finite JSON number");
    return parse_number();
  }

  Json parse_object(int depth) {
    ++at_;
    std::vector<Json::Member> members;
    skip_space();
    if (at_ < text_.size() && text_[at_] == '}') {
      ++at_;
      return Json::object(std::move(members));
    }
    while (true) {
      skip_space();
      if (at_ >= text_.size() || text_[at_] != '"') fail("key must be a string");
      std::string key = parse_string();
      skip_space();
      if (at_ >= text_.size() || text_[at_] != ':') fail("expected ':'");
      ++at_;
      skip_space();
      Json value = parse_value(depth + 1);
      // A duplicate key keeps its first position and its last value, as in a
      // Python dict.
      auto existing = std::find_if(members.begin(), members.end(),
                                   [&](const Json::Member &member) { return member.first == key; });
      if (existing != members.end())
        existing->second = std::move(value);
      else
        members.emplace_back(std::move(key), std::move(value));
      skip_space();
      if (at_ < text_.size() && text_[at_] == ',') {
        ++at_;
        continue;
      }
      if (at_ < text_.size() && text_[at_] == '}') {
        ++at_;
        return Json::object(std::move(members));
      }
      fail("expected ',' or '}'");
    }
  }

  Json parse_array(int depth) {
    ++at_;
    std::vector<Json> values;
    skip_space();
    if (at_ < text_.size() && text_[at_] == ']') {
      ++at_;
      return Json::array(std::move(values));
    }
    while (true) {
      skip_space();
      values.push_back(parse_value(depth + 1));
      skip_space();
      if (at_ < text_.size() && text_[at_] == ',') {
        ++at_;
        continue;
      }
      if (at_ < text_.size() && text_[at_] == ']') {
        ++at_;
        return Json::array(std::move(values));
      }
      fail("expected ',' or ']'");
    }
  }

  std::uint32_t hex4() {
    if (at_ + 4 > text_.size()) fail("EOF in escape");
    std::uint32_t value = 0;
    for (int i = 0; i < 4; ++i) {
      const char c = text_[at_++];
      value <<= 4;
      if (c >= '0' && c <= '9') value |= static_cast<std::uint32_t>(c - '0');
      else if (c >= 'a' && c <= 'f') value |= static_cast<std::uint32_t>(c - 'a' + 10);
      else if (c >= 'A' && c <= 'F') value |= static_cast<std::uint32_t>(c - 'A' + 10);
      else fail("invalid escape");
    }
    return value;
  }

  static void append_utf8(std::string &out, std::uint32_t cp) {
    if (cp < 0x80) {
      out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
      out.push_back(static_cast<char>(0xc0 | (cp >> 6)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
    } else if (cp < 0x10000) {
      out.push_back(static_cast<char>(0xe0 | (cp >> 12)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
    } else {
      out.push_back(static_cast<char>(0xf0 | (cp >> 18)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3f)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
    }
  }

  std::string parse_string() {
    ++at_;
    std::string out;
    while (true) {
      if (at_ >= text_.size()) fail("EOF while parsing a string");
      const unsigned char c = static_cast<unsigned char>(text_[at_]);
      if (c == '"') {
        ++at_;
        return out;
      }
      if (c < 0x20) fail("control character in string");
      if (c != '\\') {
        out.push_back(static_cast<char>(c));
        ++at_;
        continue;
      }
      ++at_;
      if (at_ >= text_.size()) fail("EOF in escape");
      const char e = text_[at_++];
      switch (e) {
      case '"': out.push_back('"'); break;
      case '\\': out.push_back('\\'); break;
      case '/': out.push_back('/'); break;
      case 'b': out.push_back('\b'); break;
      case 'f': out.push_back('\f'); break;
      case 'n': out.push_back('\n'); break;
      case 'r': out.push_back('\r'); break;
      case 't': out.push_back('\t'); break;
      case 'u': {
        std::uint32_t cp = hex4();
        if (cp >= 0xd800 && cp <= 0xdbff) {
          if (text_.substr(at_, 2) == "\\u") {
            const std::size_t save = at_;
            at_ += 2;
            const std::uint32_t low = hex4();
            if (low >= 0xdc00 && low <= 0xdfff) {
              cp = 0x10000 + ((cp - 0xd800) << 10) + (low - 0xdc00);
            } else {
              at_ = save;
              fail("lone leading surrogate in hex escape");
            }
          } else {
            fail("lone leading surrogate in hex escape");
          }
        } else if (cp >= 0xdc00 && cp <= 0xdfff) {
          fail("lone trailing surrogate in hex escape");
        }
        append_utf8(out, cp);
        break;
      }
      default:
        fail("invalid escape");
      }
    }
  }

  Json parse_number() {
    const std::size_t start = at_;
    bool negative = false;
    if (at_ < text_.size() && text_[at_] == '-') {
      negative = true;
      ++at_;
    }
    if (at_ >= text_.size() || !std::isdigit(static_cast<unsigned char>(text_[at_])))
      fail("expected value");
    if (text_[at_] == '0') {
      ++at_;
      if (at_ < text_.size() && std::isdigit(static_cast<unsigned char>(text_[at_])))
        fail("invalid number");
    } else {
      while (at_ < text_.size() && std::isdigit(static_cast<unsigned char>(text_[at_]))) ++at_;
    }
    bool is_float = false;
    if (at_ < text_.size() && text_[at_] == '.') {
      is_float = true;
      ++at_;
      if (at_ >= text_.size() || !std::isdigit(static_cast<unsigned char>(text_[at_])))
        fail("invalid number");
      while (at_ < text_.size() && std::isdigit(static_cast<unsigned char>(text_[at_]))) ++at_;
    }
    if (at_ < text_.size() && (text_[at_] == 'e' || text_[at_] == 'E')) {
      is_float = true;
      ++at_;
      if (at_ < text_.size() && (text_[at_] == '+' || text_[at_] == '-')) ++at_;
      if (at_ >= text_.size() || !std::isdigit(static_cast<unsigned char>(text_[at_])))
        fail("invalid number");
      while (at_ < text_.size() && std::isdigit(static_cast<unsigned char>(text_[at_]))) ++at_;
    }
    const std::string token(text_.substr(start, at_ - start));
    const auto as_double = [&] {
      const double value = std::strtod(token.c_str(), nullptr);
      if (!std::isfinite(value)) fail("number out of range");
      return Json::floating(value);
    };
    if (is_float) return as_double();
    const std::string_view digits = std::string_view(token).substr(negative ? 1 : 0);
    std::uint64_t magnitude = 0;
    const auto [end, error] =
        std::from_chars(digits.data(), digits.data() + digits.size(), magnitude);
    const bool overflow = error != std::errc() || end != digits.data() + digits.size();
    if (!negative) {
      if (!overflow) return Json::unsigned_integer(magnitude);
      if (dialect_ == Dialect::Python) fail("integer is outside the JSON number range");
      return as_double();
    }
    constexpr std::uint64_t kMinMagnitude = std::uint64_t{1} << 63;
    if (dialect_ == Dialect::Serde) {
      // serde_json: -0 and integers below i64::MIN are floats.
      if (overflow || magnitude == 0 || magnitude > kMinMagnitude) return as_double();
    } else if (overflow || magnitude > kMinMagnitude) {
      fail("integer is outside the JSON number range");
    }
    if (magnitude == kMinMagnitude) return Json::integer(std::numeric_limits<std::int64_t>::min());
    return Json::integer(-static_cast<std::int64_t>(magnitude));
  }

  std::string_view text_;
  Dialect dialect_;
  std::size_t at_ = 0;
};

}  // namespace

Json parse_python_json(std::string_view text) {
  return Parser(text, Parser::Dialect::Python).parse_document();
}

Json parse_serde_json(std::string_view text) {
  return Parser(text, Parser::Dialect::Serde).parse_document();
}

namespace {

// serde_json 1.0.151's f64 serialization (the zmij crate): shortest
// round-trip digits, decimal notation for decimal exponents in [-5, 15]
// (always with a fraction), scientific with a signed exponent otherwise.
std::string serde_float(double value) {
  if (value == 0.0) return std::signbit(value) ? "-0.0" : "0.0";
  char buffer[64];
  const auto converted =
      std::to_chars(buffer, buffer + sizeof(buffer), value, std::chars_format::scientific);
  std::string_view scientific(buffer, static_cast<std::size_t>(converted.ptr - buffer));
  std::string out;
  if (scientific.front() == '-') {
    out.push_back('-');
    scientific.remove_prefix(1);
  }
  const std::size_t e = scientific.find('e');
  std::string digits;
  for (const char c : scientific.substr(0, e))
    if (c != '.') digits.push_back(c);
  while (digits.size() > 1 && digits.back() == '0') digits.pop_back();
  const int exponent = std::stoi(std::string(scientific.substr(e + 1)));
  const int length = static_cast<int>(digits.size());
  const int kk = exponent + 1;  // 10^(kk-1) <= v < 10^kk
  const int k = kk - length;
  if (0 <= k && kk <= 16) {
    out += digits;
    out.append(static_cast<std::size_t>(kk - length), '0');
    out += ".0";
  } else if (0 < kk && kk <= 16) {
    out += digits.substr(0, static_cast<std::size_t>(kk));
    out += '.';
    out += digits.substr(static_cast<std::size_t>(kk));
  } else if (-5 < kk && kk <= 0) {
    out += "0.";
    out.append(static_cast<std::size_t>(-kk), '0');
    out += digits;
  } else {
    out += digits[0];
    if (length > 1) {
      out += '.';
      out += digits.substr(1);
    }
    // zmij writes the exponent sign always: 1e+21, 1.5e-7.
    out += kk - 1 >= 0 ? "e+" : "e-";
    out += std::to_string(std::abs(kk - 1));
  }
  return out;
}

void serialize(const Json &value, std::string &out, bool spaced, bool python_floats) {
  switch (value.kind()) {
  case Json::Kind::Null: out += "null"; return;
  case Json::Kind::Bool: out += value.as_bool() ? "true" : "false"; return;
  case Json::Kind::Int: out += std::to_string(value.as_int()); return;
  case Json::Kind::UInt: out += std::to_string(value.as_uint()); return;
  case Json::Kind::Float:
    out += python_floats ? detail::python_float_repr(value.as_float()) : serde_float(value.as_float());
    return;
  case Json::Kind::String: out += json::quote_string(value.as_string()); return;
  case Json::Kind::Array: {
    out.push_back('[');
    bool first = true;
    for (const Json &item : value.as_array()) {
      if (!first) out += spaced ? ", " : ",";
      first = false;
      serialize(item, out, spaced, python_floats);
    }
    out.push_back(']');
    return;
  }
  case Json::Kind::Object: {
    out.push_back('{');
    bool first = true;
    for (const auto &[key, member] : value.as_object()) {
      if (!first) out += spaced ? ", " : ",";
      first = false;
      out += json::quote_string(key);
      out += spaced ? ": " : ":";
      serialize(member, out, spaced, python_floats);
    }
    out.push_back('}');
    return;
  }
  }
}

}  // namespace

std::string stringify_spaced(const Json &value) {
  std::string out;
  serialize(value, out, true, false);
  return out;
}

std::string python_dumps_compact(const Json &value) {
  std::string out;
  serialize(value, out, false, true);
  return out;
}

namespace {
std::string serde_display(const Json &value) {
  std::string out;
  serialize(value, out, false, false);
  return out;
}

std::string python_string_repr(const std::string &text) {
  const bool use_double = text.find('\'') != std::string::npos && text.find('"') == std::string::npos;
  const char quote = use_double ? '"' : '\'';
  std::string out(1, quote);
  for (const unsigned char c : text) {
    if (c == '\\') out += "\\\\";
    else if (c == static_cast<unsigned char>(quote)) out += std::string("\\") + quote;
    else if (c == '\n') out += "\\n";
    else if (c == '\r') out += "\\r";
    else if (c == '\t') out += "\\t";
    else if (c < 0x20 || c == 0x7f) {
      char buffer[8];
      std::snprintf(buffer, sizeof(buffer), "\\x%02x", c);
      out += buffer;
    } else {
      out.push_back(static_cast<char>(c));
    }
  }
  out.push_back(quote);
  return out;
}
}  // namespace

std::string python_repr(const Json &value) {
  switch (value.kind()) {
  case Json::Kind::Null: return "None";
  case Json::Kind::Bool: return value.as_bool() ? "True" : "False";
  case Json::Kind::Int: return std::to_string(value.as_int());
  case Json::Kind::UInt: return std::to_string(value.as_uint());
  case Json::Kind::Float: return detail::python_float_repr(value.as_float());
  case Json::Kind::String: return python_string_repr(value.as_string());
  case Json::Kind::Array: {
    std::string out = "[";
    bool first = true;
    for (const Json &item : value.as_array()) {
      if (!first) out += ", ";
      first = false;
      out += python_repr(item);
    }
    return out + "]";
  }
  case Json::Kind::Object: {
    std::string out = "{";
    bool first = true;
    for (const auto &[key, member] : value.as_object()) {
      if (!first) out += ", ";
      first = false;
      out += python_string_repr(key) + ": " + python_repr(member);
    }
    return out + "}";
  }
  }
  return {};
}

// --- Prompt ----------------------------------------------------------------

void Prompt::push_special(std::string_view token) {
  if (token.empty()) return;
  const std::size_t start = text.size();
  text += token;
  special_ranges.emplace_back(start, text.size());
}

void Prompt::append(const Prompt &other) {
  const std::size_t offset = text.size();
  text += other.text;
  for (const auto &[start, end] : other.special_ranges)
    special_ranges.emplace_back(start + offset, end + offset);
}

namespace {

constexpr std::string_view kBos = "<｜begin▁of▁sentence｜>";
constexpr std::string_view kEos = "<｜end▁of▁sentence｜>";
constexpr std::string_view kThinkingStart = "<think>";
constexpr std::string_view kThinkingEnd = "</think>";
constexpr std::string_view kUser = "<｜User｜>";
constexpr std::string_view kAssistant = "<｜Assistant｜>";
constexpr std::string_view kLatestReminder = "<｜latest_reminder｜>";
constexpr std::string_view kDsml = "｜DSML｜";
// v4/mod.rs ASSISTANT_SPECIAL_TOKENS, in pattern order.
constexpr std::string_view kAssistantSpecialTokens[] = {
    "<｜ref｜>", "<｜/ref｜>", "<｜box｜>", "<｜/box｜>",
    "<｜point｜>", "<｜/point｜>", "<｜polygon｜>", "<｜/polygon｜>"};

constexpr std::string_view kReasoningEffortHigh =
    "Reasoning Effort: Absolute maximum with no shortcuts permitted.\n"
    "You MUST be very thorough in your thinking and comprehensively decompose the problem to "
    "resolve the root cause, rigorously stress-testing your logic against all potential paths, "
    "edge cases, and adversarial scenarios.\n"
    "Explicitly write out your entire deliberation process, documenting every intermediate step, "
    "considered alternative, and rejected hypothesis to ensure absolutely no assumption is left "
    "unchecked.\n\n";
constexpr std::string_view kReasoningEffortMax =
    "Reasoning Effort: Beyond maximum — exhaustive, relentless, and uncompromising.\n"
    "You MUST reason with the utmost depth and rigor, leaving absolutely nothing to chance: "
    "exhaustively decompose the problem into its most fundamental components, trace every "
    "causal chain to its root, and resolve the underlying cause rather than any surface "
    "symptom.\n"
    "Do not stop reasoning until you have independently verified the solution from multiple "
    "angles and are certain that no assumption remains unchecked and no error remains "
    "undiscovered.\n\n";
constexpr std::string_view kJsonObjectSystemPrompt =
    "You are a helpful assistant designed to output JSON.\n## Response Format:\n\nReply with "
    "JSON object ONLY.";

// --- serde deserialization errors -------------------------------------------

[[noreturn]] void body_error(const std::string &detail) {
  throw ConversionError("invalid request body: " + detail);
}
[[noreturn]] void bad_request(const std::string &detail) { throw ConversionError(detail); }

std::string backticked_list(std::initializer_list<std::string_view> names) {
  std::string out;
  const std::size_t count = names.size();
  std::size_t index = 0;
  for (const std::string_view name : names) {
    if (index > 0) out += count == 2 ? " or " : ", ";
    out += "`" + std::string(name) + "`";
    ++index;
  }
  return out;
}

// serde::de::Error::unknown_variant.
[[noreturn]] void unknown_variant(std::string_view variant,
                                  std::initializer_list<std::string_view> expected) {
  std::string message = "unknown variant `" + std::string(variant) + "`, expected ";
  if (expected.size() > 2) message += "one of ";
  body_error(message + backticked_list(expected));
}

// serde's Unexpected for a serde_json::Value.
std::string unexpected(const Json &value) {
  switch (value.kind()) {
  case Json::Kind::Null: return "null";
  case Json::Kind::Bool: return std::string("boolean `") + (value.as_bool() ? "true" : "false") + "`";
  case Json::Kind::Int: return "integer `" + std::to_string(value.as_int()) + "`";
  case Json::Kind::UInt: return "integer `" + std::to_string(value.as_uint()) + "`";
  case Json::Kind::Float: return "floating point `" + serde_float(value.as_float()) + "`";
  case Json::Kind::String: return "string " + json::quote_string(value.as_string());
  case Json::Kind::Array: return "sequence";
  case Json::Kind::Object: return "map";
  }
  return {};
}
[[noreturn]] void invalid_type(const Json &value, std::string_view expected) {
  body_error("invalid type: " + unexpected(value) + ", expected " + std::string(expected));
}

const Json &required(const Json &object, std::string_view field) {
  const Json *value = object.find(field);
  if (value == nullptr) body_error("missing field `" + std::string(field) + "`");
  return *value;
}
std::string string_field(const Json &value) {
  if (!value.is_string()) invalid_type(value, "a string");
  return value.as_string();
}
std::optional<std::string> optional_string(const Json &object, std::string_view field) {
  const Json *value = object.find(field);
  if (value == nullptr || value->is_null()) return std::nullopt;
  return string_field(*value);
}
std::optional<bool> optional_bool(const Json &object, std::string_view field) {
  const Json *value = object.find(field);
  if (value == nullptr || value->is_null()) return std::nullopt;
  if (!value->is_bool()) invalid_type(*value, "a boolean");
  return value->as_bool();
}
void require_map(const Json &value, std::string_view expected) {
  if (!value.is_object()) invalid_type(value, expected);
}
void require_seq(const Json &value) {
  if (!value.is_array()) invalid_type(value, "a sequence");
}

// --- the deserialized request (schema.rs) -----------------------------------

struct ContentBlock {
  enum class Type { Text, ImageUrl, File } type = Type::Text;
  std::string text;
};
struct Content {
  bool is_list = false;
  std::string text;
  std::vector<ContentBlock> blocks;
};
struct RequestToolCall {
  std::string id;
  std::string name;
  std::string arguments;
};
struct RequestMessage {
  enum class Role { System, User, Assistant, Tool, LatestReminder } role = Role::User;
  std::optional<Content> content;
  std::optional<std::string> reasoning_content;
  std::optional<std::vector<RequestToolCall>> tool_calls;
  std::optional<bool> prefix;
  std::string tool_call_id;
  std::string reminder;
};
struct RequestTool {
  std::string name;
  std::optional<std::string> description;
  std::optional<Json> parameters;
  std::optional<bool> strict;
};
struct RequestResponseFormat {
  enum class Type { JsonObject, JsonSchema, Regex, Text } type = Type::Text;
  Json schema;
  std::optional<bool> strict;
  std::string regex;
};
struct Request {
  std::vector<RequestMessage> messages;
  std::string model;
  std::optional<RequestResponseFormat> response_format;
  std::optional<std::vector<RequestTool>> tools;
  std::optional<std::string> tool_choice;  // "none" | "auto" | "required" | "named"
  std::string named_tool;
  std::optional<std::string> reasoning_effort;
  std::optional<bool> thinking_enabled;
};

Content parse_content(const Json &value) {
  Content content;
  if (value.is_string()) {
    content.text = value.as_string();
    return content;
  }
  if (!value.is_array()) body_error("content should be a string or a list");
  content.is_list = true;
  for (const Json &block : value.as_array()) {
    require_map(block, "internally tagged enum ChatCompletionRequestContentBlock");
    const Json *type = block.find("type");
    if (type == nullptr) body_error("missing field `type`");
    const std::string tag = string_field(*type);
    ContentBlock parsed;
    if (tag == "text") {
      parsed.type = ContentBlock::Type::Text;
      parsed.text = string_field(required(block, "text"));
    } else if (tag == "image_url") {
      parsed.type = ContentBlock::Type::ImageUrl;
      require_map(required(block, "image_url"), "struct ChatCompletionImageUrl");
      (void)string_field(required(required(block, "image_url"), "url"));
    } else if (tag == "file") {
      parsed.type = ContentBlock::Type::File;
    } else {
      unknown_variant(tag, {"text", "image_url", "file"});
    }
    content.blocks.push_back(std::move(parsed));
  }
  return content;
}

RequestMessage parse_message(const Json &value) {
  require_map(value, "internally tagged enum ChatCompletionRequestMessage");
  const Json *role = value.find("role");
  if (role == nullptr) body_error("missing field `role`");
  const std::string tag = string_field(*role);
  RequestMessage message;
  if (tag == "system" || tag == "user") {
    message.role = tag == "system" ? RequestMessage::Role::System : RequestMessage::Role::User;
    message.content = parse_content(required(value, "content"));
    (void)optional_string(value, "name");
  } else if (tag == "assistant") {
    message.role = RequestMessage::Role::Assistant;
    if (const Json *content = value.find("content"); content != nullptr && !content->is_null())
      message.content = parse_content(*content);
    message.reasoning_content = optional_string(value, "reasoning_content");
    (void)optional_string(value, "name");
    if (const Json *calls = value.find("tool_calls"); calls != nullptr && !calls->is_null()) {
      require_seq(*calls);
      std::vector<RequestToolCall> parsed;
      for (const Json &call : calls->as_array()) {
        require_map(call, "struct ChatCompletionRequestToolCall");
        RequestToolCall tool_call;
        const Json *id = call.find("id");
        const Json *type = call.find("type");
        const Json *function = call.find("function");
        if (id != nullptr) tool_call.id = string_field(*id);
        if (type != nullptr) {
          const std::string type_name = string_field(*type);
          if (type_name != "function") unknown_variant(type_name, {"function"});
        }
        if (function != nullptr) {
          require_map(*function, "struct ChatCompletionRequestFunctionCall");
          const Json *name = function->find("name");
          const Json *arguments = function->find("arguments");
          if (name != nullptr) tool_call.name = string_field(*name);
          if (arguments != nullptr) tool_call.arguments = string_field(*arguments);
          if (name == nullptr) body_error("missing field `name`");
          if (arguments == nullptr) body_error("missing field `arguments`");
        }
        if (id == nullptr) body_error("missing field `id`");
        if (type == nullptr) body_error("missing field `type`");
        if (function == nullptr) body_error("missing field `function`");
        parsed.push_back(std::move(tool_call));
      }
      message.tool_calls = std::move(parsed);
    }
    message.prefix = optional_bool(value, "prefix");
  } else if (tag == "tool") {
    message.role = RequestMessage::Role::Tool;
    const Json *content = value.find("content");
    const Json *id = value.find("tool_call_id");
    if (content != nullptr) message.content = parse_content(*content);
    if (id != nullptr) message.tool_call_id = string_field(*id);
    if (content == nullptr) body_error("missing field `content`");
    if (id == nullptr) body_error("missing field `tool_call_id`");
  } else if (tag == "latest_reminder") {
    message.role = RequestMessage::Role::LatestReminder;
    message.reminder = string_field(required(value, "content"));
  } else {
    unknown_variant(tag, {"system", "user", "assistant", "tool", "latest_reminder"});
  }
  return message;
}

Request parse_request(const Json &body) {
  require_map(body, "struct ChatCompletionRequest");
  Request request;
  bool has_messages = false;
  bool has_model = false;
  for (const auto &[key, value] : body.as_object()) {
    if (key == "messages") {
      has_messages = true;
      require_seq(value);
      for (const Json &message : value.as_array()) request.messages.push_back(parse_message(message));
    } else if (key == "model") {
      has_model = true;
      request.model = string_field(value);
    } else if (key == "response_format") {
      if (value.is_null()) continue;
      require_map(value, "internally tagged enum ChatCompletionResponseFormat");
      const Json *type = value.find("type");
      if (type == nullptr) body_error("missing field `type`");
      const std::string tag = string_field(*type);
      RequestResponseFormat format;
      if (tag == "json_object") {
        format.type = RequestResponseFormat::Type::JsonObject;
      } else if (tag == "json_schema") {
        format.type = RequestResponseFormat::Type::JsonSchema;
        const Json &schema = required(value, "json_schema");
        require_map(schema, "struct ChatCompletionResponseFormatJsonSchema");
        format.schema = required(schema, "schema");
        (void)optional_string(schema, "name");
        format.strict = optional_bool(schema, "strict");
      } else if (tag == "regex") {
        format.type = RequestResponseFormat::Type::Regex;
        format.regex = string_field(required(value, "regex"));
      } else if (tag == "text") {
        format.type = RequestResponseFormat::Type::Text;
      } else {
        unknown_variant(tag, {"json_object", "json_schema", "regex", "text"});
      }
      request.response_format = std::move(format);
    } else if (key == "tools") {
      if (value.is_null()) continue;
      require_seq(value);
      std::vector<RequestTool> tools;
      for (const Json &tool : value.as_array()) {
        require_map(tool, "struct ChatCompletionTool");
        const Json *type = tool.find("type");
        const Json *function = tool.find("function");
        if (type != nullptr) {
          const std::string type_name = string_field(*type);
          if (type_name != "function") unknown_variant(type_name, {"function"});
        }
        RequestTool parsed;
        if (function != nullptr) {
          require_map(*function, "struct ChatCompletionFunctionDefinition");
          const Json *name = function->find("name");
          if (name != nullptr) parsed.name = string_field(*name);
          parsed.description = optional_string(*function, "description");
          if (const Json *parameters = function->find("parameters");
              parameters != nullptr && !parameters->is_null())
            parsed.parameters = *parameters;
          parsed.strict = optional_bool(*function, "strict");
          if (name == nullptr) body_error("missing field `name`");
        }
        if (type == nullptr) body_error("missing field `type`");
        if (function == nullptr) body_error("missing field `function`");
        tools.push_back(std::move(parsed));
      }
      request.tools = std::move(tools);
    } else if (key == "tool_choice") {
      if (value.is_null()) continue;
      if (value.is_string() && (value.as_string() == "none" || value.as_string() == "auto" ||
                                value.as_string() == "required")) {
        request.tool_choice = value.as_string();
      } else if (value.is_object() && value.find("type") != nullptr) {
        const Json *function = value.find("function");
        if (function == nullptr) body_error("missing field `function`");
        request.tool_choice = "named";
        request.named_tool = string_field(required(*function, "name"));
      } else {
        body_error("expected one of `none`, `auto`, `required` or a tool");
      }
    } else if (key == "reasoning_effort") {
      if (value.is_null()) continue;
      const std::string effort = string_field(value);
      if (effort != "none" && effort != "minimal" && effort != "low" && effort != "medium" &&
          effort != "high" && effort != "xhigh" && effort != "ultra" && effort != "max")
        unknown_variant(effort, {"none", "minimal", "low", "medium", "high", "xhigh", "ultra", "max"});
      request.reasoning_effort = effort;
    } else if (key == "thinking") {
      if (value.is_null()) continue;
      require_map(value, "struct ChatCompletionThinking");
      const std::string type = string_field(required(value, "type"));
      if (type == "enabled" || type == "adaptive")
        request.thinking_enabled = true;
      else if (type == "disabled")
        request.thinking_enabled = false;
      else
        unknown_variant(type, {"enabled", "disabled"});
    }
  }
  if (!has_messages) body_error("missing field `messages`");
  if (!has_model) body_error("missing field `model`");
  return request;
}

// --- convert.rs and the validation it calls ---------------------------------

void validate_tool_name(const std::string &name, const std::string &path) {
  if (name.empty())
    bad_request("Invalid '" + path +
                ".name': empty string. Expected a string with minimum length 1, but got an "
                "empty string instead.");
  if (name.size() > 128)
    bad_request("Invalid '" + path +
                ".name': string too long. Expected a string with maximum length 128, but got "
                "a string with length " +
                std::to_string(name.size()) + " instead.");
  for (const unsigned char c : name)
    if (!(std::isalnum(c) || c == '_' || c == '-'))
      bad_request("Invalid '" + path +
                  ".name': string does not match pattern. Expected a string that matches the "
                  "pattern '^[a-zA-Z0-9_-]+$'.");
}

// Rust str::trim_start (Unicode White_Space).
std::size_t unicode_space_length(std::string_view text, std::size_t at) {
  const unsigned char c = static_cast<unsigned char>(text[at]);
  if (c == ' ' || (c >= 0x09 && c <= 0x0d)) return 1;
  const std::string_view rest = text.substr(at);
  for (const std::string_view space :
       {"\u0085", " ", " ", " ", " ", " ", " ", " ",
        " ", " ", " ", " ", " ", " ", " ", " ",
        " ", " ", "　"})
    if (rest.starts_with(space)) return space.size();
  return 0;
}

Prompt strip_billing_header(Prompt content) {
  const std::string &text = content.text;
  if (!text.starts_with("x-anthropic-billing-header")) return content;
  std::size_t start = std::string::npos;
  for (const std::string_view pattern : {std::string_view("\n"), std::string_view("You are")}) {
    const std::size_t found = text.find(pattern);
    if (found != std::string::npos) start = std::min(start, found);
  }
  if (start == std::string::npos) return Prompt{};
  while (start < text.size()) {
    const std::size_t length = unicode_space_length(text, start);
    if (length == 0) break;
    start += length;
  }
  // Prompt::split_off(start): the suffix, with its special ranges.
  Prompt suffix;
  suffix.text = text.substr(start);
  for (const auto &[begin, end] : content.special_ranges)
    if (begin >= start) suffix.special_ranges.emplace_back(begin - start, end - start);
  return suffix;
}

// Message content as one prompt for DeepSeek-V4-Pro (without image support,
// image and file blocks render as a placeholder).
Prompt into_content(const Content &content,bool image_support) {
  if (!content.is_list) {
    Prompt prompt;
    prompt.push_plain(content.text);
    return prompt;
  }
  Prompt joined;
  for (std::size_t index = 0; index < content.blocks.size(); ++index) {
    if (index > 0) joined.push_plain("\n\n");
    const ContentBlock &block = content.blocks[index];
    if(block.type==ContentBlock::Type::Text)joined.push_plain(block.text);
    else if(block.type==ContentBlock::Type::ImageUrl && image_support)
      joined.push_special("<｜deepseek_image｜>");
    else joined.push_plain("[Unsupported Image]");
  }
  return joined;
}

std::vector<InputMessage> transform_messages(const std::vector<RequestMessage> &messages,bool image_support) {
  if (messages.empty()) bad_request("Empty input messages");
  std::vector<InputMessage> result;
  for (std::size_t index = 0; index < messages.size(); ++index) {
    const RequestMessage &message = messages[index];
    switch (message.role) {
    case RequestMessage::Role::System: {
      Prompt content = strip_billing_header(into_content(*message.content,image_support));
      if (!content.empty()) {
        InputMessage system;
        system.role = InputMessage::Role::System;
        system.content = std::move(content);
        result.push_back(std::move(system));
      }
      break;
    }
    case RequestMessage::Role::User: {
      InputMessage user;
      user.role = InputMessage::Role::User;
      user.content = into_content(*message.content,image_support);
      result.push_back(std::move(user));
      break;
    }
    case RequestMessage::Role::Assistant: {
      if (!message.content && !message.tool_calls)
        bad_request("Invalid assistant message: content or tool_calls must be set");
      const std::string content = message.content ? into_content(*message.content,image_support).text : "";
      std::vector<InputMessage> tool_results;
      std::optional<std::vector<ToolCall>> input_tool_calls;
      if (message.tool_calls) {
        const auto &calls = *message.tool_calls;
        const std::size_t count = calls.size();
        if (count == 0)
          bad_request("Invalid 'messages[" + std::to_string(index) +
                      "].tool_calls': empty array. Expected an array with minimum length 1, "
                      "but got an empty array instead.");
        std::set<std::string> ids;
        for (const RequestToolCall &call : calls) {
          if (ids.count(call.id))
            bad_request("Duplicate value for 'tool_call_id' of " + call.id + " in message[" +
                        std::to_string(index) + "]");
          ids.insert(call.id);
        }
        std::set<std::string> checked;
        for (std::size_t n = 0; n < count; ++n) {
          ++index;
          if (index >= messages.size() || messages[index].role != RequestMessage::Role::Tool)
            bad_request("An assistant message with 'tool_calls' must be followed by tool "
                        "messages responding to each 'tool_call_id'. (insufficient tool "
                        "messages following tool_calls message)");
          const RequestMessage &tool = messages[index];
          if (!ids.count(tool.tool_call_id))
            bad_request("An assistant message with 'tool_calls' must be followed by tool "
                        "messages responding to each 'tool_call_id', The following "
                        "tool_call_ids did not have response messages: " +
                        tool.tool_call_id);
          if (checked.count(tool.tool_call_id))
            bad_request("Duplicate value for 'tool_call_id' of " + tool.tool_call_id +
                        " in message[" + std::to_string(index) + "]");
          checked.insert(tool.tool_call_id);
          InputMessage result_message;
          result_message.role = InputMessage::Role::Tool;
          result_message.content = into_content(*tool.content,image_support);
          result_message.tool_call_id = tool.tool_call_id;
          tool_results.push_back(std::move(result_message));
        }
        std::vector<ToolCall> converted;
        for (const RequestToolCall &call : calls)
          converted.push_back({call.id, call.name, call.arguments});
        input_tool_calls = std::move(converted);
      }
      InputMessage assistant;
      assistant.role = InputMessage::Role::Assistant;
      assistant.assistant_content = content;
      assistant.reasoning_content = message.reasoning_content;
      assistant.tool_calls = std::move(input_tool_calls);
      assistant.prefix = message.prefix == std::optional<bool>(true);
      result.push_back(std::move(assistant));
      for (auto &tool_result : tool_results) result.push_back(std::move(tool_result));
      break;
    }
    case RequestMessage::Role::Tool:
      bad_request("Messages with role 'tool' must be a response to a preceding message with "
                  "'tool_calls'");
    case RequestMessage::Role::LatestReminder: {
      InputMessage reminder;
      reminder.role = InputMessage::Role::LatestReminder;
      reminder.reminder = message.reminder;
      result.push_back(std::move(reminder));
      break;
    }
    }
  }
  return result;
}

bool is_empty_thinking_tool_call_id(const std::string &id) {
  const bool ascii = std::all_of(id.begin(), id.end(),
                                 [](char c) { return static_cast<unsigned char>(c) < 0x80; });
  return ascii && ((id.size() > 10 && id.substr(8, 3) == "ET_") ||
                   (id.size() > 7 && id.substr(6, 2) == "ET"));
}

// Assistant reasoning_content: dropped outside thinking mode, an empty string
// when missing in thinking mode (never rejected).
void normalize_reasoning_content(std::vector<InputMessage> &messages, bool thinking_mode) {
  for (InputMessage &message : messages) {
    if (message.role != InputMessage::Role::Assistant) continue;
    if (!thinking_mode) {
      message.reasoning_content.reset();
      continue;
    }
    if (!message.reasoning_content) message.reasoning_content = std::string();
  }
}

bool validate_prefix(const std::vector<InputMessage> &messages) {
  for (std::size_t index = 0; index < messages.size(); ++index) {
    if (messages[index].role == InputMessage::Role::Assistant && messages[index].prefix) {
      if (index != messages.size() - 1)
        bad_request("Invalid completion message: prefix set true with message which is not "
                    "final message or message role is not assistant");
      return true;
    }
  }
  return false;
}

bool contains_json_instruction(const std::vector<InputMessage> &messages) {
  for (const InputMessage &message : messages) {
    const std::string *content = nullptr;
    switch (message.role) {
    case InputMessage::Role::System:
    case InputMessage::Role::User:
    case InputMessage::Role::Tool: content = &message.content.text; break;
    case InputMessage::Role::Assistant: content = &message.assistant_content; break;
    case InputMessage::Role::LatestReminder: content = &message.reminder; break;
    }
    for (std::size_t i = 0; i + 4 <= content->size(); ++i) {
      std::string window = content->substr(i, 4);
      for (char &c : window) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
      if (window == "json") return true;
    }
  }
  return false;
}

// --- json_schema.rs strict normalization -------------------------------------

struct StrictSchemaError {
  std::string serde;  // a deserialization error (wrapped by the caller)
};

std::optional<std::string> schema_description(const Json &object) {
  const Json *value = object.find("description");
  if (value == nullptr || value->is_null()) return std::nullopt;
  if (!value->is_string())
    throw StrictSchemaError{"invalid type: " + unexpected(*value) + ", expected a string"};
  return value->as_string();
}

Json normalize_strict(const Json &schema, bool allow_empty_object);

// A typed JSON schema (tagged by "type") normalized and re-serialized: unknown
// keys are dropped, known ones are emitted in a fixed order.
Json normalize_typed(const Json &schema, const std::string &type, bool allow_empty_object) {
  std::vector<Json::Member> out;
  out.emplace_back("type", Json::string(type));
  const auto description = schema_description(schema);
  const auto put_number = [&](std::string_view key, bool integer) {
    const Json *value = schema.find(key);
    if (value == nullptr || value->is_null()) return;
    if (integer) {
      if (value->kind() != Json::Kind::Int &&
          !(value->kind() == Json::Kind::UInt &&
            value->as_uint() <= static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())))
        throw StrictSchemaError{"invalid type: " + unexpected(*value) + ", expected i64"};
    } else if (!value->is_number()) {
      throw StrictSchemaError{"invalid type: " + unexpected(*value) + ", expected a number"};
    }
    out.emplace_back(std::string(key), *value);
  };
  if (type == "object") {
    std::vector<Json::Member> properties;
    if (const Json *value = schema.find("properties"); value != nullptr && !value->is_null()) {
      if (!value->is_object())
        throw StrictSchemaError{"invalid type: " + unexpected(*value) + ", expected a map"};
      for (const auto &[key, member] : value->as_object())
        properties.emplace_back(key, member);
    }
    std::optional<bool> additional;
    if (const Json *value = schema.find("additionalProperties"); value != nullptr && !value->is_null()) {
      if (!value->is_bool())
        throw StrictSchemaError{"invalid type: " + unexpected(*value) + ", expected a boolean"};
      additional = value->as_bool();
    }
    std::optional<std::vector<std::string>> required_keys;
    if (const Json *value = schema.find("required"); value != nullptr && !value->is_null()) {
      if (!value->is_array())
        throw StrictSchemaError{"invalid type: " + unexpected(*value) + ", expected a sequence"};
      required_keys.emplace();
      for (const Json &key : value->as_array()) {
        if (!key.is_string())
          throw StrictSchemaError{"invalid type: " + unexpected(key) + ", expected a string"};
        required_keys->push_back(key.as_string());
      }
    }
    std::optional<std::vector<Json::Member>> defs;
    if (const Json *value = schema.find("$def"); value != nullptr && !value->is_null()) {
      if (!value->is_object())
        throw StrictSchemaError{"invalid type: " + unexpected(*value) + ", expected a map"};
      defs.emplace(value->as_object());
    }
    // Deserialization of nested schemas happens before normalization.
    if (!allow_empty_object && properties.empty())
      bad_request("An object with no properties is not allowed.");
    for (auto &[key, member] : properties) member = normalize_strict(member, false);
    if (defs)
      for (auto &[key, member] : *defs) member = normalize_strict(member, false);
    if (required_keys) {
      std::set<std::string> seen;
      for (const std::string &key : *required_keys) {
        const bool known = std::any_of(properties.begin(), properties.end(),
                                       [&](const Json::Member &m) { return m.first == key; });
        if (!known) bad_request("Required property '" + key + "' not found in object");
        if (!seen.insert(key).second) bad_request("Duplicate required property '" + key + "'");
      }
      if (seen.size() != properties.size())
        bad_request("Required properties must match all properties in the object");
    }
    if (additional == std::optional<bool>(true))
      bad_request("additionalProperties should not be true");
    std::vector<Json> required_list;
    for (const auto &[key, member] : properties) required_list.push_back(Json::string(key));
    out.emplace_back("properties", Json::object(std::move(properties)));
    out.emplace_back("additionalProperties", Json::boolean(false));
    out.emplace_back("required", Json::array(std::move(required_list)));
    if (description) out.emplace_back("description", Json::string(*description));
    if (defs) out.emplace_back("$def", Json::object(std::move(*defs)));
  } else if (type == "string") {
    if (description) out.emplace_back("description", Json::string(*description));
    if (const Json *value = schema.find("pattern"); value != nullptr && !value->is_null()) {
      if (!value->is_string())
        throw StrictSchemaError{"invalid type: " + unexpected(*value) + ", expected a string"};
      out.emplace_back("pattern", *value);
    }
    if (const Json *value = schema.find("format"); value != nullptr && !value->is_null()) {
      if (!value->is_string())
        throw StrictSchemaError{"invalid type: " + unexpected(*value) + ", expected a string"};
      const std::string &format = value->as_string();
      static const std::map<std::string, std::string> kFormats = {
          {"email", "email"}, {"hostname", "hostname"}, {"ipv4", "ipv4"},
          {"ipv6", "ipv6"}, {"uuid", "uuid"}};
      if (!kFormats.count(format))
        throw StrictSchemaError{"unknown variant `" + format +
                                "`, expected one of `email`, `hostname`, `ipv4`, `ipv6`, `uuid`"};
      out.emplace_back("format", *value);
    }
    if (const Json *value = schema.find("enum"); value != nullptr && !value->is_null()) {
      if (!value->is_array())
        throw StrictSchemaError{"invalid type: " + unexpected(*value) + ", expected a sequence"};
      for (const Json &item : value->as_array())
        if (!item.is_string())
          throw StrictSchemaError{"invalid type: " + unexpected(item) + ", expected a string"};
      out.emplace_back("enum", *value);
    }
  } else if (type == "number" || type == "integer") {
    const bool integer = type == "integer";
    if (description) out.emplace_back("description", Json::string(*description));
    for (const std::string_view key : {"const", "default", "minimum", "maximum", "exclusiveMinimum",
                                        "exclusiveMaximum", "multipleOf"})
      put_number(key, integer);
  } else if (type == "boolean" || type == "null") {
    if (description) out.emplace_back("description", Json::string(*description));
  } else if (type == "array") {
    const Json *items = schema.find("items");
    if (items == nullptr) throw StrictSchemaError{"missing field `items`"};
    Json normalized_items = normalize_strict(*items, false);
    out.emplace_back("items", std::move(normalized_items));
    if (description) out.emplace_back("description", Json::string(*description));
  } else {
    throw StrictSchemaError{"unknown variant `" + type +
                            "`, expected one of `object`, `string`, `number`, `integer`, "
                            "`boolean`, `array`, `null`"};
  }
  return Json::object(std::move(out));
}

Json normalize_strict(const Json &schema, bool allow_empty_object) {
  if (!schema.is_object())
    throw StrictSchemaError{"one of `type`, `anyOf`, `$ref` field is required"};
  if (const Json *type = schema.find("type")) {
    if (type->is_array()) {
      std::vector<Json> types;
      for (const Json &item : type->as_array()) {
        if (!item.is_string())
          throw StrictSchemaError{"invalid type: " + unexpected(item) + ", expected a string"};
        const std::string &name = item.as_string();
        if (name != "string" && name != "number" && name != "integer" && name != "boolean" &&
            name != "null")
          throw StrictSchemaError{"unknown variant `" + name +
                                  "`, expected one of `string`, `number`, `integer`, "
                                  "`boolean`, `null`"};
        types.push_back(item);
      }
      std::vector<Json::Member> out;
      out.emplace_back("type", Json::array(std::move(types)));
      if (const auto description = schema_description(schema))
        out.emplace_back("description", Json::string(*description));
      return Json::object(std::move(out));
    }
    if (!type->is_string())
      throw StrictSchemaError{"invalid type: " + unexpected(*type) + ", expected a string"};
    return normalize_typed(schema, type->as_string(), allow_empty_object);
  }
  if (const Json *any_of = schema.find("anyOf")) {
    if (!any_of->is_array())
      throw StrictSchemaError{"invalid type: " + unexpected(*any_of) + ", expected a sequence"};
    std::vector<Json> items;
    for (const Json &item : any_of->as_array()) {
      if (!item.is_object() || item.find("type") == nullptr || !item.find("type")->is_string())
        throw StrictSchemaError{"missing field `type`"};
      items.push_back(normalize_typed(item, item.find("type")->as_string(), allow_empty_object));
    }
    std::vector<Json::Member> out;
    out.emplace_back("anyOf", Json::array(std::move(items)));
    if (const auto description = schema_description(schema))
      out.emplace_back("description", Json::string(*description));
    return Json::object(std::move(out));
  }
  if (const Json *ref = schema.find("$ref")) {
    if (!ref->is_string())
      throw StrictSchemaError{"invalid type: " + unexpected(*ref) + ", expected a string"};
    return Json::object({{"$ref", *ref}});
  }
  throw StrictSchemaError{"one of `type`, `anyOf`, `$ref` field is required"};
}

Json normalize_strict_schema(const Json &schema, bool allow_empty_object,
                             const std::string &error_prefix, const std::string &top_level_error) {
  Json normalized;
  try {
    normalized = normalize_strict(schema, allow_empty_object);
  } catch (const StrictSchemaError &error) {
    bad_request(error_prefix + error.serde);
  }
  const Json *type = normalized.find("type");
  if (type == nullptr || !type->is_string() || type->as_string() != "object")
    bad_request(top_level_error);
  return normalized;
}

std::optional<Json> normalize_tool_parameters(const std::string &name,
                                              const std::optional<Json> &parameters,
                                              std::optional<bool> strict) {
  if (strict == std::optional<bool>(true)) {
    const Json schema = parameters ? *parameters
                                   : Json::object({{"type", Json::string("object")},
                                                   {"properties", Json::object()},
                                                   {"additionalProperties", Json::boolean(false)},
                                                   {"required", Json::array()}});
    return normalize_strict_schema(schema, true, "Invalid tool parameters schema : ",
                                   "The top level of the function parameters schema must be an "
                                   "object.");
  }
  if (!parameters) return std::nullopt;
  // JSON Schema meta-validation of the parameters is not implemented.
  const Json *type = parameters->find("type");
  const Json null;
  const Json &schema_type = type != nullptr ? *type : null;
  if (!(schema_type.is_string() && schema_type.as_string() == "object"))
    bad_request("Invalid schema for function '" + name +
                "': schema must be a JSON Schema of 'type: \"object\"', got 'type: " +
                serde_display(schema_type) + "'.");
  return parameters;
}

ThinkingInitialStage thinking_initial_stage(const std::vector<InputMessage> &messages) {
  if (!messages.empty() && messages.back().role == InputMessage::Role::Assistant &&
      messages.back().prefix) {
    const InputMessage &last = messages.back();
    if (!last.assistant_content.empty()) return ThinkingInitialStage::ContentContinuation;
    if (last.reasoning_content && !last.reasoning_content->empty())
      return ThinkingInitialStage::ReasoningContinuation;
    return ThinkingInitialStage::ReasoningStart;
  }
  return ThinkingInitialStage::ReasoningStart;
}

}  // namespace

ConvertedRequest convert_chat_completion(const Json &body,bool image_support) {
  const Request request = parse_request(body);
  if (request.model != "DeepSeek-V4-Pro" && request.model != "DeepSeek-V4.1-Flash")
    bad_request("The supported API model names are DeepSeek-V4-Pro, DeepSeek-V4.1-Flash, but you "
                "passed " +
                request.model + ".");
  // reasoning.rs resolve_thinking_mode (default thinking mode on).
  bool thinking_mode = true;
  if (request.thinking_enabled)
    thinking_mode = *request.thinking_enabled;
  else if (request.reasoning_effort)
    thinking_mode = *request.reasoning_effort != "none";
  std::optional<ReasoningEffort> reasoning_effort;
  if (thinking_mode) {
    reasoning_effort = ReasoningEffort::High;
    if (const auto &effort = request.reasoning_effort) {
      if (*effort == "minimal" || *effort == "low") reasoning_effort = ReasoningEffort::Low;
      else if (*effort == "xhigh") reasoning_effort = ReasoningEffort::Xhigh;
      else if (*effort == "ultra" || *effort == "max") reasoning_effort = ReasoningEffort::Max;
    }
  }
  const std::vector<RequestTool> tools = request.tools.value_or(std::vector<RequestTool>{});
  for (std::size_t index = 0; index < tools.size(); ++index)
    validate_tool_name(tools[index].name, "tools[" + std::to_string(index) + "].function");
  const bool has_tools = !tools.empty();
  const bool has_tool_context =
      has_tools || std::any_of(request.messages.begin(), request.messages.end(),
                               [](const RequestMessage &message) {
                                 return (message.role == RequestMessage::Role::Assistant &&
                                         message.tool_calls) ||
                                        message.role == RequestMessage::Role::Tool;
                               });
  std::vector<InputMessage> messages = transform_messages(request.messages,image_support);
  normalize_reasoning_content(messages, thinking_mode);
  const bool is_prefix_continuation = validate_prefix(messages);
  const bool json_mode = request.response_format &&
                         request.response_format->type == RequestResponseFormat::Type::JsonObject;
  if (json_mode && !contains_json_instruction(messages))
    bad_request("Prompt must contain the word 'json' in some form to use 'response_format' of "
                "type 'json_object'.");
  // convert_tools / client_tools.rs convert_client_tools.
  std::vector<ToolDefinition> definitions;
  ToolChoice tool_choice = ToolChoice::Auto;
  if (request.tool_choice == std::optional<std::string>("none")) {
    tool_choice = ToolChoice::None;
  } else if (!tools.empty()) {
    std::set<std::string> names;
    for (const RequestTool &tool : tools) {
      if (!names.insert(tool.name).second) bad_request("Tool names must be unique.");
      std::optional<Json> parameters =
          normalize_tool_parameters(tool.name, tool.parameters, tool.strict);
      definitions.push_back({tool.name, tool.description,
                             parameters ? std::move(*parameters) : Json::object(), tool.strict});
    }
    bool required_choice = false;
    if (request.tool_choice == std::optional<std::string>("named")) {
      if (!names.count(request.named_tool))
        bad_request("Invalid value for 'tool_call': no function named '" + request.named_tool +
                    "' was specified in the 'tools' parameter.");
      definitions.erase(std::remove_if(definitions.begin(), definitions.end(),
                                       [&](const ToolDefinition &tool) {
                                         return tool.name != request.named_tool;
                                       }),
                        definitions.end());
      required_choice = true;
    } else if (request.tool_choice == std::optional<std::string>("required")) {
      required_choice = true;
    }
    if (required_choice && thinking_mode)
      bad_request("Thinking mode does not support this tool_choice");
    tool_choice = required_choice ? ToolChoice::Required : ToolChoice::Auto;
  }
  if (json_mode && is_prefix_continuation)
    bad_request("response_format json_object should not be used with prefix");
  if (has_tool_context && is_prefix_continuation)
    bad_request("Function call should not be used with prefix");
  ResponseFormat response_format;
  if (const auto &format = request.response_format) {
    switch (format->type) {
    case RequestResponseFormat::Type::JsonObject:
      response_format.kind = ResponseFormat::Kind::JsonObject;
      break;
    case RequestResponseFormat::Type::JsonSchema:
      // Strict schemas are normalized (the constraint's copy); others are not
      // meta-validated.
      if (format->strict == std::optional<bool>(true))
        (void)normalize_strict_schema(format->schema, false, "Invalid json schema: ",
                                      "The top level of the json schema must be an object.");
      response_format.kind = ResponseFormat::Kind::JsonSchema;
      response_format.schema = format->schema;
      break;
    case RequestResponseFormat::Type::Regex:
      response_format.kind = ResponseFormat::Kind::Regex;
      break;
    case RequestResponseFormat::Type::Text:
      break;
    }
  }
  // output_constraint.rs resolve_output_constraint (its errors only).
  if (!definitions.empty() && tool_choice != ToolChoice::None &&
      std::any_of(definitions.begin(), definitions.end(),
                  [](const ToolDefinition &tool) { return tool.strict == std::optional<bool>(true); })) {
    if (std::any_of(definitions.begin(), definitions.end(), [](const ToolDefinition &tool) {
          return tool.strict != std::optional<bool>(true);
        }))
      bad_request("Cannot use strict tool with non-strict tool in the same request");
    if (request.response_format) bad_request("response_format should not be used with tools");
  }
  ConvertedRequest converted;
  if (thinking_mode) converted.thinking_initial_stage = thinking_initial_stage(messages);
  converted.conversation.messages = std::move(messages);
  converted.conversation.thinking_mode = thinking_mode;
  converted.conversation.tools = std::move(definitions);
  converted.conversation.tool_choice = tool_choice;
  converted.conversation.reasoning_effort = reasoning_effort;
  converted.conversation.response_format = std::move(response_format);
  return converted;
}

// --- dsv4.rs render_conversation ---------------------------------------------

namespace {

// Recipe's V4.1 renderer uses Python-style floating-point JSON spellings;
// V4 uses serde's spellings. Both retain object declaration order.
std::string render_json(const Json& value, bool v41) {
  std::string out;
  serialize(value, out, true, v41);
  return out;
}

void push_assistant_content(Prompt &prompt, const std::string &content) {
  std::size_t cursor = 0;
  while (cursor <= content.size()) {
    // Leftmost-first match among the grounding tokens (aho-corasick's
    // standard semantics: the earliest start, then the first pattern).
    std::size_t best = std::string::npos;
    std::string_view best_token;
    for (const std::string_view token : kAssistantSpecialTokens) {
      const std::size_t found = content.find(token, cursor);
      if (found < best) {
        best = found;
        best_token = token;
      }
    }
    if (best == std::string::npos) break;
    prompt.push_plain(std::string_view(content).substr(cursor, best - cursor));
    prompt.push_special(best_token);
    cursor = best + best_token.size();
  }
  prompt.push_plain(std::string_view(content).substr(cursor));
}

// v4/mod.rs parse_tool_call_arguments.
std::vector<Json::Member> parse_tool_call_arguments(const ToolCall &call) {
  try {
    Json parsed = parse_serde_json(call.arguments);
    if (parsed.is_object()) return parsed.as_object();
  } catch (const std::invalid_argument &) {
  }
  return {{"arguments", Json::string(call.arguments)}};
}

Prompt render_tool_prompt(const std::vector<ToolDefinition> &tools, bool v41 = false) {
  const std::string calls=v41?" calls":"tool_calls", invoke=v41?" invoke":"invoke", parameter=v41?" parameter":"parameter";
  Prompt prompt;
  const auto plain = [&](std::string_view text) { prompt.push_plain(text); };
  const auto dsml = [&] { prompt.push_special(kDsml); };
  plain("## Tools\n\nYou have access to a set of tools to help answer the user's question. You "
        "can invoke tools by writing a \"<");
  dsml();
  plain(calls + ">\" block like the following:\n\n<");
  dsml();
  plain(calls + ">\n<");
  dsml();
  plain(invoke + " name=\"$TOOL_NAME\">\n<");
  dsml();
  plain(parameter + " name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</");
  dsml();
  plain(parameter + ">\n...\n</");
  dsml();
  plain(invoke + ">\n<");
  dsml();
  plain(invoke + " name=\"$TOOL_NAME2\">\n...\n</");
  dsml();
  plain(invoke + ">\n</");
  dsml();
  plain(calls + ">\n\nString parameters should be specified as is and set `string=\"true\"`. "
        "For all other types (numbers, booleans, arrays, objects), pass the value in JSON format "
        "and set `string=\"false\"`.\n\nIf thinking_mode is enabled (triggered by ");
  prompt.push_special(kThinkingStart);
  plain("), you MUST output your complete reasoning inside ");
  prompt.push_special(kThinkingStart);
  plain("...");
  prompt.push_special(kThinkingEnd);
  plain(" BEFORE any tool calls or final response.\n\nOtherwise, output directly after ");
  prompt.push_special(kThinkingEnd);
  plain(" with tool calls or final response.\n\n### Available Tool Schemas\n\n");
  for (const ToolDefinition &tool : tools) {
    const Json definition = Json::object({{"name", Json::string(tool.name)},
                                          {"description", Json::string(tool.description.value_or(""))},
                                          {"parameters", tool.parameters}});
    plain(render_json(definition, v41));
    plain("\n");
  }
  plain("\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke "
        "tool calls.\n");
  return prompt;
}

void push_tool_calls(Prompt &prompt, const std::vector<ToolCall> &tool_calls, bool v41 = false) {
  const std::string calls=v41?" calls":"tool_calls", invoke=v41?" invoke":"invoke", parameter=v41?" parameter":"parameter";
  prompt.push_plain("\n\n<");
  prompt.push_special(kDsml);
  prompt.push_plain(calls + ">\n");
  for (const ToolCall &call : tool_calls) {
    prompt.push_plain("<");
    prompt.push_special(kDsml);
    prompt.push_plain(invoke + " name=\"" + call.name + "\">\n");
    const auto arguments = parse_tool_call_arguments(call);
    if (v41 && arguments.empty()) prompt.push_plain("\n");
    for (const auto &[key, value] : arguments) {
      const bool is_string = value.is_string();
      const std::string rendered = is_string ? value.as_string() : render_json(value, v41);
      prompt.push_plain("<");
      prompt.push_special(kDsml);
      prompt.push_plain(parameter + " name=\"" + key + "\" string=\"" + (is_string ? "true" : "false") +
                        "\">" + rendered + "</");
      prompt.push_special(kDsml);
      prompt.push_plain(parameter + ">\n");
    }
    prompt.push_plain("</");
    prompt.push_special(kDsml);
    prompt.push_plain(invoke + ">\n");
  }
  prompt.push_plain("</");
  prompt.push_special(kDsml);
  prompt.push_plain(calls + ">");
}

// dsv4.rs normalize_messages.
std::vector<InputMessage> normalize_messages(const std::vector<InputMessage> &messages) {
  std::vector<InputMessage> system_messages;
  std::vector<InputMessage> other;
  for (const InputMessage &message : messages) {
    if (message.role == InputMessage::Role::System) {
      if (!message.content.empty()) system_messages.push_back(message);
      continue;
    }
    if (message.role == InputMessage::Role::User && !other.empty() &&
        other.back().role == InputMessage::Role::User) {
      if (!message.content.empty()) {
        if (!other.back().content.empty()) other.back().content.push_plain("\n\n");
        other.back().content.append(message.content);
      }
      continue;
    }
    other.push_back(message);
  }
  std::vector<std::pair<std::size_t, std::size_t>> ranges;
  for (std::size_t index = 0; index < other.size(); ++index) {
    InputMessage &message = other[index];
    if (message.role == InputMessage::Role::Assistant && message.tool_calls) {
      std::stable_sort(message.tool_calls->begin(), message.tool_calls->end(),
                       [](const ToolCall &a, const ToolCall &b) { return a.id < b.id; });
      if (!message.tool_calls->empty())
        ranges.emplace_back(index + 1, index + 1 + message.tool_calls->size());
    }
  }
  for (const auto &[begin, end] : ranges) {
    if (end > other.size()) continue;
    // (is not a tool result, tool_call_id) with a missing id first.
    std::stable_sort(other.begin() + static_cast<std::ptrdiff_t>(begin),
                     other.begin() + static_cast<std::ptrdiff_t>(end),
                     [](const InputMessage &a, const InputMessage &b) {
                       const bool a_other = a.role != InputMessage::Role::Tool;
                       const bool b_other = b.role != InputMessage::Role::Tool;
                       if (a_other != b_other) return !a_other;
                       if (a_other) return false;
                       if (a.tool_call_id.has_value() != b.tool_call_id.has_value())
                         return !a.tool_call_id.has_value();
                       if (!a.tool_call_id) return false;
                       return *a.tool_call_id < *b.tool_call_id;
                     });
  }
  for (auto &message : other) system_messages.push_back(std::move(message));
  return system_messages;
}

void add_system_messages(std::vector<InputMessage> &messages, std::optional<Prompt> tool_prompt,
                         const ResponseFormat &response_format) {
  std::optional<Prompt> format_prompt;
  if (response_format.kind == ResponseFormat::Kind::JsonObject) {
    format_prompt.emplace();
    format_prompt->push_plain(kJsonObjectSystemPrompt);
  } else if (response_format.kind == ResponseFormat::Kind::JsonSchema) {
    format_prompt.emplace();
    format_prompt->push_plain(
        "## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n" +
        stringify_spaced(response_format.schema));
  }
  if (!tool_prompt && !format_prompt) return;
  std::size_t index = 0;
  while (index < messages.size() && messages[index].role == InputMessage::Role::System) ++index;
  if (index == 0) {
    InputMessage empty;
    empty.role = InputMessage::Role::System;
    messages.insert(messages.begin(), std::move(empty));
    index = 1;
  }
  for (auto *content : {&tool_prompt, &format_prompt}) {
    if (!*content) continue;
    InputMessage system;
    system.role = InputMessage::Role::System;
    system.content = std::move(**content);
    messages.insert(messages.begin() + static_cast<std::ptrdiff_t>(index), std::move(system));
    ++index;
  }
}

}  // namespace

Prompt render_dsv4(const Conversation &conversation) {
  std::vector<InputMessage> messages = normalize_messages(conversation.messages);
  const bool renders_tool_prompt =
      conversation.tool_choice != ToolChoice::None && !conversation.tools.empty();
  add_system_messages(messages,
                      renders_tool_prompt ? std::optional<Prompt>(render_tool_prompt(conversation.tools))
                                          : std::nullopt,
                      conversation.response_format);
  const bool drop_thinking = !renders_tool_prompt;
  const bool thinking_mode = conversation.thinking_mode;
  Prompt prompt;
  prompt.push_special(kBos);
  if (thinking_mode) {
    const auto effort = conversation.reasoning_effort;
    if (effort == ReasoningEffort::Max)
      prompt.push_plain(kReasoningEffortMax);
    else if (effort != ReasoningEffort::Low)
      prompt.push_plain(kReasoningEffortHigh);
  }
  bool has_system = false;
  bool previous_is_user = false;
  bool previous_is_tool = false;
  for (std::size_t index = 0; index < messages.size(); ++index) {
    const InputMessage &message = messages[index];
    switch (message.role) {
    case InputMessage::Role::System:
      if (has_system) prompt.push_plain("\n\n");
      prompt.append(message.content);
      has_system = true;
      break;
    case InputMessage::Role::User:
      if (previous_is_user || previous_is_tool)
        prompt.push_plain("\n\n");
      else
        prompt.push_special(kUser);
      prompt.append(message.content);
      break;
    case InputMessage::Role::Assistant:
      prompt.push_special(kAssistant);
      if (message.reasoning_content && (message.prefix || !drop_thinking)) {
        prompt.push_special(kThinkingStart);
        push_assistant_content(prompt, *message.reasoning_content);
      }
      if (!thinking_mode || !message.prefix || !message.assistant_content.empty())
        prompt.push_special(kThinkingEnd);
      push_assistant_content(prompt, message.assistant_content);
      if (message.tool_calls) push_tool_calls(prompt, *message.tool_calls);
      if (index + 1 < messages.size() || !message.prefix) prompt.push_special(kEos);
      break;
    case InputMessage::Role::Tool:
      if (previous_is_tool)
        prompt.push_plain("\n\n");
      else
        prompt.push_special(kUser);
      prompt.push_plain("<tool_result>");
      prompt.append(message.content);
      prompt.push_plain("</tool_result>");
      break;
    case InputMessage::Role::LatestReminder:
      prompt.push_special(kLatestReminder);
      prompt.push_plain(message.reminder);
      break;
    }
    previous_is_user = message.role == InputMessage::Role::User;
    previous_is_tool = message.role == InputMessage::Role::Tool;
  }
  const bool prefix_continuation = !messages.empty() &&
                                   messages.back().role == InputMessage::Role::Assistant &&
                                   messages.back().prefix;
  if (!prefix_continuation) {
    prompt.push_special(kAssistant);
    prompt.push_special(thinking_mode ? kThinkingStart : kThinkingEnd);
  }
  if (conversation.tool_choice == ToolChoice::Required && renders_tool_prompt) {
    prompt.push_plain("\n\n<");
    prompt.push_special(kDsml);
    prompt.push_plain("tool_calls>\n");
  }
  return prompt;
}

Prompt render_dsv41(const Conversation &conversation, std::optional<int> effort_budget) {
  std::vector<InputMessage> messages = conversation.messages;
  std::erase_if(messages,[](const InputMessage& m){return m.role==InputMessage::Role::System && m.content.empty();});
  // Tool results follow their assistant message in the order of its tool
  // calls, whatever order the request sent them in.
  for (std::size_t index = 0; index < messages.size(); ++index) {
    if (messages[index].role != InputMessage::Role::Assistant || !messages[index].tool_calls) continue;
    const std::vector<ToolCall> &calls = *messages[index].tool_calls;
    std::size_t end = index + 1;
    while (end < messages.size() && messages[end].role == InputMessage::Role::Tool) ++end;
    const auto call_position = [&calls](const InputMessage &result) {
      for (std::size_t position = 0; result.tool_call_id && position < calls.size(); ++position)
        if (calls[position].id == *result.tool_call_id) return position;
      return std::size_t{0};
    };
    std::stable_sort(messages.begin() + static_cast<std::ptrdiff_t>(index + 1),
                     messages.begin() + static_cast<std::ptrdiff_t>(end),
                     [&](const InputMessage &a, const InputMessage &b) {
                       return call_position(a) < call_position(b);
                     });
    index = end - 1;
  }
  const bool renders_tool_prompt =
      conversation.tool_choice != ToolChoice::None && !conversation.tools.empty();
  const bool has_format=conversation.response_format.kind==ResponseFormat::Kind::JsonObject ||
      conversation.response_format.kind==ResponseFormat::Kind::JsonSchema;
  if(conversation.thinking_mode || renders_tool_prompt || has_format) {
    if(messages.empty() || messages.front().role!=InputMessage::Role::System) {
      InputMessage initial;initial.role=InputMessage::Role::System;
      messages.insert(messages.begin(),std::move(initial));
    }
    Prompt initial;
    if(conversation.thinking_mode) {
      const int budget=effort_budget.value_or(conversation.reasoning_effort==ReasoningEffort::Low?50:
          conversation.reasoning_effort==ReasoningEffort::Max?100:75);
      if(budget<1 || budget>100)throw std::invalid_argument("V4.1 effort budget must be in [1, 100]");
      initial.push_plain("Reasoning Effort: "+std::to_string(budget)+
          " (range 1-100, the higher the value, the more thorough the reasoning)\n\n");
    }
    initial.append(messages.front().content);
    if(renders_tool_prompt) {initial.push_plain("\n\n");initial.append(render_tool_prompt(conversation.tools,true));}
    if(has_format) {
      initial.push_plain("\n\n");
      initial.push_plain(conversation.response_format.kind==ResponseFormat::Kind::JsonObject?
          "## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n{\"type\": \"json_object\"}":"## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n"+
          render_json(conversation.response_format.schema, true));
    }
    messages.front().content=std::move(initial);
  }
  const bool drop_thinking = !renders_tool_prompt;
  const bool thinking_mode = conversation.thinking_mode;
  Prompt prompt;
  prompt.push_special(kBos);
  bool has_system = false;
  bool previous_is_user = false;
  bool previous_is_tool = false;
  for (std::size_t index = 0; index < messages.size(); ++index) {
    const InputMessage &message = messages[index];
    switch (message.role) {
    case InputMessage::Role::System:
      prompt.push_special("<｜System｜>");
      prompt.append(message.content);
      has_system = true;
      break;
    case InputMessage::Role::User:
      if (previous_is_user || previous_is_tool)
        prompt.push_plain("\n\n");
      else
        prompt.push_special(kUser);
      prompt.append(message.content);
      break;
    case InputMessage::Role::Assistant:
      prompt.push_special(kAssistant);
      if (message.reasoning_content && (message.prefix || !drop_thinking)) {
        prompt.push_special(kThinkingStart);
        push_assistant_content(prompt, *message.reasoning_content);
      }
      if (!thinking_mode || !message.prefix || !message.assistant_content.empty())
        prompt.push_special(kThinkingEnd);
      push_assistant_content(prompt, message.assistant_content);
      if (message.tool_calls) push_tool_calls(prompt, *message.tool_calls,true);
      if (index + 1 < messages.size() || !message.prefix) prompt.push_special(kEos);
      break;
    case InputMessage::Role::Tool:
      if (previous_is_tool)
        prompt.push_plain("\n\n");
      else
        prompt.push_special(kUser);
      prompt.push_plain("<tool_result>");
      prompt.append(message.content);
      prompt.push_plain("</tool_result>");
      break;
    case InputMessage::Role::LatestReminder:
      prompt.push_special(kLatestReminder);
      prompt.push_plain(message.reminder);
      break;
    }
    previous_is_user = message.role == InputMessage::Role::User;
    previous_is_tool = message.role == InputMessage::Role::Tool;
  }
  const bool prefix_continuation = !messages.empty() &&
                                   messages.back().role == InputMessage::Role::Assistant &&
                                   messages.back().prefix;
  if (!prefix_continuation) {
    prompt.push_special(kAssistant);
    prompt.push_special(thinking_mode ? kThinkingStart : kThinkingEnd);
  }
  if (conversation.tool_choice == ToolChoice::Required && renders_tool_prompt) {
    prompt.push_plain("\n\n<");
    prompt.push_special(kDsml);
    prompt.push_plain(" calls>\n");
  }
  return prompt;
}

std::vector<std::uint32_t> encode_prompt(const Tokenizer &tokenizer, const Prompt &prompt) {
  std::vector<std::uint32_t> ids;
  std::size_t start = 0;
  const auto plain = [&](std::size_t end) {
    const auto encoded = tokenizer.encode_plain(std::string_view(prompt.text).substr(start, end - start));
    ids.insert(ids.end(), encoded.begin(), encoded.end());
  };
  for (const auto &[begin, end] : prompt.special_ranges) {
    plain(begin);
    const std::string_view token = std::string_view(prompt.text).substr(begin, end - begin);
    const auto id = tokenizer.added_token_id(token);
    if (!id)
      throw std::runtime_error("failed to encode conversation: special token \"" +
                               std::string(token) + "\" is not in the added vocabulary");
    ids.push_back(*id);
    start = end;
  }
  plain(prompt.text.size());
  return ids;
}

// --- DeepSeekRecipe ---------------------------------------------------------

namespace {

constexpr std::string_view kModelName = "DeepSeek-V4-Pro";

// pre_normalize(body): the server's request body rewritten for recipe's Chat
// Completions adapter.
Json pre_normalize(const Json &body) {
  Json request = body;
  const Json *thinking = request.find("thinking");
  const bool enabled = thinking != nullptr && thinking->is_bool() && thinking->as_bool();
  request.set("thinking", Json::object({{"type", Json::string(enabled ? "enabled" : "disabled")}}));
  if (const Json *format = request.find("response_format");
      format != nullptr && format->is_object()) {
    const Json *type = format->find("type");
    if (type != nullptr && type->is_string() && type->as_string() == "structural_tag")
      request.erase("response_format");
  }
  const Json *tools = request.find("tools");
  const bool has_tools = tools != nullptr && tools->is_array() && !tools->as_array().empty();
  const Json *choice = request.find("tool_choice");
  const bool choice_none = choice != nullptr && choice->is_string() && choice->as_string() == "none";
  if (!has_tools || choice_none) {
    request.erase("tools");
    request.erase("tool_choice");
  } else if (choice != nullptr &&
             ((choice->is_string() && choice->as_string() == "required") || choice->is_object())) {
    // The server enforces the choice with its grammar, which expects the model
    // to open the calls block itself.
    request.set("tool_choice", Json::string("auto"));
  }
  Json *messages = request.find("messages");
  for (Json &message : messages->as_array()) {
    if (!message.is_object()) continue;
    if (Json *role = message.find("role"); role != nullptr && role->is_string() &&
                                           role->as_string() == "developer")
      *role = Json::string("system");
    if (Json *calls = message.find("tool_calls"); calls != nullptr && calls->is_array()) {
      for (Json &call : calls->as_array()) {
        Json *function = call.is_object() ? call.find("function") : nullptr;
        if (function == nullptr || !function->is_object()) continue;
        if (Json *arguments = function->find("arguments");
            arguments != nullptr && !arguments->is_string())
          *arguments = Json::string(python_dumps_compact(*arguments));
      }
    }
  }
  const Json *continue_final = request.find("continue_final_message");
  const bool continued = continue_final != nullptr && continue_final->is_bool() &&
                         continue_final->as_bool();
  request.erase("continue_final_message");
  if (continued && !messages->as_array().empty()) {
    Json &last = messages->as_array().back();
    if (const Json *role = last.find("role");
        role != nullptr && role->is_string() && role->as_string() == "assistant")
      last.set("prefix", Json::boolean(true));
  }
  return request;
}

constexpr std::pair<std::string_view, std::string_view> kTaskTokens[] = {
    {"action", "<｜action｜>"}, {"query", "<｜query｜>"},   {"authority", "<｜authority｜>"},
    {"domain", "<｜domain｜>"}, {"title", "<｜title｜>"}, {"read_url", "<｜read_url｜>"}};

std::uint32_t token_id(const Tokenizer &tokenizer, std::string_view token) {
  const auto id = tokenizer.added_token_id(token);
  if (!id) throw std::runtime_error("the tokenizer has no " + std::string(token) + " token");
  return *id;
}

}  // namespace

DeepSeekRecipe::DeepSeekRecipe(const Tokenizer &tokenizer, ModelVersion version) : tokenizer_(tokenizer),version_(version) {}

std::vector<std::uint32_t> DeepSeekRecipe::encode(const Json &body, std::string_view task,
                                                  std::string *text, std::optional<int> effort_budget) const {
  Json normalized = pre_normalize(body);
  normalized.set("model", Json::string(version_==ModelVersion::V41?"DeepSeek-V4.1-Flash":std::string(kModelName)));
  if(effort_budget)normalized.set("reasoning_effort",Json::string("high"));
  const ConvertedRequest converted = convert_chat_completion(normalized,version_==ModelVersion::V41);
  const Prompt prompt = version_==ModelVersion::V41?render_dsv41(converted.conversation):render_dsv4(converted.conversation);
  std::vector<std::uint32_t> ids = encode_prompt(tokenizer_, prompt);
  if (text != nullptr) *text = prompt.text;
  if (effort_budget && converted.conversation.thinking_mode) {
    const auto rendered = tokenizer_.encode_plain("Reasoning Effort: 75");
    const auto at = std::search(ids.begin(), ids.end(), rendered.begin(), rendered.end());
    if (at == ids.end())
      throw std::invalid_argument("deepseek-recipe rendered no reasoning effort line");
    const auto offset = at - ids.begin();
    const auto replacement = tokenizer_.encode_plain("Reasoning Effort: " + std::to_string(*effort_budget));
    ids.erase(at, at + static_cast<std::ptrdiff_t>(rendered.size()));
    ids.insert(ids.begin() + offset, replacement.begin(), replacement.end());
  }
  if (task.empty()) return ids;
  // `action` follows the generation header, other tasks replace it.
  const Json *thinking = body.find("thinking");
  const bool thinking_on = thinking != nullptr && thinking->is_bool() && thinking->as_bool();
  const std::uint32_t header[] = {token_id(tokenizer_, kAssistant),
                                  token_id(tokenizer_, thinking_on ? kThinkingStart : kThinkingEnd)};
  if (ids.size() < 2 || ids[ids.size() - 2] != header[0] || ids.back() != header[1])
    throw std::invalid_argument("task requires the conversation to end with a user message");
  std::string_view task_token;
  for (const auto &[name, token] : kTaskTokens)
    if (name == task) task_token = token;
  if (task_token.empty()) throw std::invalid_argument("unknown task " + std::string(task));
  const std::uint32_t task_id = token_id(tokenizer_, task_token);
  if (task != "action") ids.resize(ids.size() - 2);
  ids.push_back(task_id);
  return ids;
}

std::optional<ThinkingInitialStage> DeepSeekRecipe::parse_start(bool thinking, std::string_view task,
                                                                const Json *continued) const {
  if (!thinking || (!task.empty() && task != "action")) return std::nullopt;
  if (continued == nullptr) return ThinkingInitialStage::ReasoningStart;
  if (!task.empty()) return ThinkingInitialStage::ContentContinuation;
  Json body = Json::object(
      {{"messages", Json::array({Json::object({{"role", Json::string("user")},
                                               {"content", Json::string("")}}),
                                 *continued})},
       {"thinking", Json::boolean(true)},
       {"continue_final_message", Json::boolean(true)}});
  Json normalized = pre_normalize(body);
  normalized.set("model", Json::string(version_==ModelVersion::V41?"DeepSeek-V4.1-Flash":std::string(kModelName)));
  return convert_chat_completion(normalized,version_==ModelVersion::V41).thinking_initial_stage;
}

std::vector<std::uint32_t> DeepSeekRecipe::encode_text(std::string_view text) const {
  return tokenizer_.encode(text);
}

}  // namespace qvac_grid::deepseek_recipe
