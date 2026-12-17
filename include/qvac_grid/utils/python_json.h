#pragma once

// Python-compatible text and JSON helpers for the reasoning and tool-call
// parsers: str.strip/rstrip/isspace, float.__repr__, json.loads followed by
// json.dumps(ensure_ascii=False), and partial_json_parser's completion of an
// unfinished document.

#include "qvac_grid/utils/json.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace qvac_grid {

namespace detail {

// Python str.isspace() for code points the model can emit; returns the byte
// length of the whitespace character at `at`, or 0.
inline std::size_t python_space_length(std::string_view text, std::size_t at) {
  const unsigned char c = static_cast<unsigned char>(text[at]);
  if (c == ' ' || (c >= 0x09 && c <= 0x0d) || (c >= 0x1c && c <= 0x1f))
    return 1;
  if (c < 0x80) return 0;
  const std::string_view rest = text.substr(at);
  if (rest.starts_with("\xc2\x85") || rest.starts_with("\xc2\xa0")) return 2;
  if (rest.size() >= 3 && c == 0xe2 && static_cast<unsigned char>(rest[1]) == 0x80 &&
      (static_cast<unsigned char>(rest[2]) >= 0x80 &&
           static_cast<unsigned char>(rest[2]) <= 0x8a ||
       static_cast<unsigned char>(rest[2]) == 0xa8 ||
       static_cast<unsigned char>(rest[2]) == 0xa9 ||
       static_cast<unsigned char>(rest[2]) == 0xaf))
    return 3;
  if (rest.starts_with("\xe1\x9a\x80") || rest.starts_with("\xe2\x81\x9f") ||
      rest.starts_with("\xe3\x80\x80"))
    return 3;
  return 0;
}

// Python str.strip().
inline std::string_view python_strip(std::string_view text) {
  std::size_t begin = 0;
  while (begin < text.size()) {
    const std::size_t length = python_space_length(text, begin);
    if (length == 0) break;
    begin += length;
  }
  std::size_t end = text.size();
  while (end > begin) {
    bool stripped = false;
    for (const std::size_t length : {std::size_t{1}, std::size_t{2}, std::size_t{3}}) {
      if (end - begin >= length &&
          python_space_length(text.substr(0, end), end - length) == length) {
        end -= length;
        stripped = true;
        break;
      }
    }
    if (!stripped) break;
  }
  return text.substr(begin, end - begin);
}

// Python float.__repr__ of a finite double (shortest round-trip digits).
inline std::string python_float_repr(double value) {
  if (std::isnan(value)) return "NaN";
  if (std::isinf(value)) return value < 0 ? "-Infinity" : "Infinity";
  char buffer[64];
  const auto converted = std::to_chars(
      buffer, buffer + sizeof(buffer), value, std::chars_format::scientific);
  std::string_view scientific(buffer, converted.ptr - buffer);
  std::string sign;
  if (scientific.starts_with('-')) {
    sign = "-";
    scientific.remove_prefix(1);
  }
  const std::size_t exponent_at = scientific.find('e');
  std::string digits;
  for (const char c : scientific.substr(0, exponent_at))
    if (c != '.') digits.push_back(c);
  while (digits.size() > 1 && digits.back() == '0') digits.pop_back();
  const int exponent = std::stoi(std::string(scientific.substr(exponent_at + 1)));
  const int decpt = exponent + 1;
  if (digits == "0") return sign + "0.0";
  std::string out = sign;
  if (decpt <= -4 || decpt > 16) {
    out += digits[0];
    if (digits.size() > 1) {
      out += '.';
      out += digits.substr(1);
    }
    const int e = decpt - 1;
    out += 'e';
    out += e < 0 ? '-' : '+';
    const std::string magnitude = std::to_string(std::abs(e));
    if (magnitude.size() < 2) out += '0';
    out += magnitude;
    return out;
  }
  if (decpt <= 0) {
    out += "0.";
    out += std::string(static_cast<std::size_t>(-decpt), '0');
    out += digits;
  } else if (static_cast<std::size_t>(decpt) >= digits.size()) {
    out += digits;
    out += std::string(static_cast<std::size_t>(decpt) - digits.size(), '0');
    out += ".0";
  } else {
    out += digits.substr(0, static_cast<std::size_t>(decpt));
    out += '.';
    out += digits.substr(static_cast<std::size_t>(decpt));
  }
  return out;
}

// json.loads(text) followed by json.dumps(value, ensure_ascii=False):
// insertion-ordered objects (a duplicate key keeps its first position and its
// last value), ", " and ": " separators, Python number formatting, and the
// NaN/Infinity extensions Python accepts. Throws std::runtime_error on input
// json.loads rejects.
class PythonJsonRoundTrip {
 public:
  static std::string normalize(std::string_view text, bool allow_constants = true) {
    PythonJsonRoundTrip parser(text, allow_constants);
    parser.skip_whitespace();
    Node root = parser.parse_value();
    parser.skip_whitespace();
    if (parser.position_ != text.size()) parser.fail("extra data");
    std::string out;
    dump(root, out);
    return out;
  }

  [[nodiscard]] static bool is_object(std::string_view text) {
    PythonJsonRoundTrip parser(text);
    parser.skip_whitespace();
    return parser.position_ < text.size() && text[parser.position_] == '{';
  }

  struct ObjectMember {
    std::string key;
    // True when the JSON value is a string; `value` is then the decoded text.
    // Otherwise `value` is json.dumps(value, ensure_ascii=False).
    bool is_string = false;
    std::string value;
  };

  // json.loads(text).items() for a JSON object (insertion order, last value
  // wins for duplicate keys). Throws std::runtime_error when the text is not
  // valid JSON or does not decode to an object.
  [[nodiscard]] static std::vector<ObjectMember>
  object_members(std::string_view text) {
    PythonJsonRoundTrip parser(text);
    parser.skip_whitespace();
    Node root = parser.parse_value();
    parser.skip_whitespace();
    if (parser.position_ != text.size()) parser.fail("extra data");
    if (root.kind != Node::Kind::Object)
      throw std::runtime_error("JSON value is not an object");
    std::vector<ObjectMember> members;
    for (auto& [key, node] : root.members) {
      ObjectMember member;
      member.key = key;
      member.is_string = node.is_string;
      if (node.is_string)
        member.value = std::move(node.decoded);
      else
        dump(node, member.value);
      members.push_back(std::move(member));
    }
    return members;
  }

 private:
  struct Node {
    enum class Kind { Scalar, Array, Object } kind = Kind::Scalar;
    std::string scalar;
    bool is_string = false;
    std::string decoded;
    std::vector<Node> items;
    std::vector<std::pair<std::string, Node>> members;
  };

  explicit PythonJsonRoundTrip(std::string_view text, bool allow_constants = true)
      : text_(text), allow_constants_(allow_constants) {}

  [[noreturn]] void fail(const char* reason) const {
    throw std::runtime_error(std::string("Python json.loads rejects input: ") + reason);
  }

  void skip_whitespace() {
    while (position_ < text_.size() &&
           (text_[position_] == ' ' || text_[position_] == '\t' ||
            text_[position_] == '\n' || text_[position_] == '\r'))
      ++position_;
  }

  Node parse_value() {
    if (position_ >= text_.size()) fail("expecting value");
    const char c = text_[position_];
    Node node;
    if (c == '{') {
      node.kind = Node::Kind::Object;
      ++position_;
      skip_whitespace();
      if (position_ < text_.size() && text_[position_] == '}') {
        ++position_;
        return node;
      }
      while (true) {
        skip_whitespace();
        if (position_ >= text_.size() || text_[position_] != '"')
          fail("expecting property name");
        std::string key = parse_string();
        skip_whitespace();
        if (position_ >= text_.size() || text_[position_] != ':') fail("expecting ':'");
        ++position_;
        skip_whitespace();
        Node value = parse_value();
        auto existing = std::find_if(
            node.members.begin(), node.members.end(),
            [&](const auto& member) { return member.first == key; });
        if (existing != node.members.end())
          existing->second = std::move(value);
        else
          node.members.emplace_back(std::move(key), std::move(value));
        skip_whitespace();
        if (position_ >= text_.size()) fail("unterminated object");
        if (text_[position_] == ',') {
          ++position_;
          continue;
        }
        if (text_[position_] == '}') {
          ++position_;
          return node;
        }
        fail("expecting ',' delimiter");
      }
    }
    if (c == '[') {
      node.kind = Node::Kind::Array;
      ++position_;
      skip_whitespace();
      if (position_ < text_.size() && text_[position_] == ']') {
        ++position_;
        return node;
      }
      while (true) {
        skip_whitespace();
        node.items.push_back(parse_value());
        skip_whitespace();
        if (position_ >= text_.size()) fail("unterminated array");
        if (text_[position_] == ',') {
          ++position_;
          continue;
        }
        if (text_[position_] == ']') {
          ++position_;
          return node;
        }
        fail("expecting ',' delimiter");
      }
    }
    if (c == '"') {
      node.is_string = true;
      node.decoded = parse_string();
      node.scalar = quote_json(node.decoded);
      return node;
    }
    const std::string_view rest = text_.substr(position_);
    for (const auto& [literal, output] :
         {std::pair{"true", "true"}, std::pair{"false", "false"},
          std::pair{"null", "null"}, std::pair{"NaN", "NaN"},
          std::pair{"Infinity", "Infinity"}, std::pair{"-Infinity", "-Infinity"}}) {
      const std::string_view name(literal);
      if (rest.starts_with(name)) {
        if (!allow_constants_ && (name == "NaN" || name == "Infinity" || name == "-Infinity"))
          fail("invalid JSON constant");
        position_ += name.size();
        node.scalar = output;
        return node;
      }
    }
    node.scalar = parse_number();
    return node;
  }

  std::string parse_number() {
    const std::size_t start = position_;
    if (position_ < text_.size() && text_[position_] == '-') ++position_;
    if (position_ >= text_.size()) fail("expecting value");
    if (text_[position_] == '0') {
      ++position_;
    } else if (text_[position_] >= '1' && text_[position_] <= '9') {
      while (position_ < text_.size() && std::isdigit(static_cast<unsigned char>(text_[position_])))
        ++position_;
    } else {
      fail("expecting value");
    }
    bool is_float = false;
    if (position_ < text_.size() && text_[position_] == '.' &&
        position_ + 1 < text_.size() &&
        std::isdigit(static_cast<unsigned char>(text_[position_ + 1]))) {
      is_float = true;
      ++position_;
      while (position_ < text_.size() && std::isdigit(static_cast<unsigned char>(text_[position_])))
        ++position_;
    }
    if (position_ < text_.size() && (text_[position_] == 'e' || text_[position_] == 'E')) {
      std::size_t probe = position_ + 1;
      if (probe < text_.size() && (text_[probe] == '+' || text_[probe] == '-')) ++probe;
      if (probe < text_.size() && std::isdigit(static_cast<unsigned char>(text_[probe]))) {
        is_float = true;
        position_ = probe;
        while (position_ < text_.size() && std::isdigit(static_cast<unsigned char>(text_[position_])))
          ++position_;
      }
    }
    const std::string literal(text_.substr(start, position_ - start));
    if (!is_float) return literal == "-0" ? "0" : literal;
    return python_float_repr(std::strtod(literal.c_str(), nullptr));
  }

  static void append_utf8(std::string& out, std::uint32_t code_point) {
    if (code_point < 0x80) {
      out.push_back(static_cast<char>(code_point));
    } else if (code_point < 0x800) {
      out.push_back(static_cast<char>(0xc0 | (code_point >> 6)));
      out.push_back(static_cast<char>(0x80 | (code_point & 0x3f)));
    } else if (code_point < 0x10000) {
      out.push_back(static_cast<char>(0xe0 | (code_point >> 12)));
      out.push_back(static_cast<char>(0x80 | ((code_point >> 6) & 0x3f)));
      out.push_back(static_cast<char>(0x80 | (code_point & 0x3f)));
    } else {
      out.push_back(static_cast<char>(0xf0 | (code_point >> 18)));
      out.push_back(static_cast<char>(0x80 | ((code_point >> 12) & 0x3f)));
      out.push_back(static_cast<char>(0x80 | ((code_point >> 6) & 0x3f)));
      out.push_back(static_cast<char>(0x80 | (code_point & 0x3f)));
    }
  }

  std::uint32_t parse_hex4() {
    if (position_ + 4 > text_.size()) fail("invalid \\uXXXX escape");
    std::uint32_t value = 0;
    for (int i = 0; i < 4; ++i) {
      const char c = text_[position_++];
      value <<= 4;
      if (c >= '0' && c <= '9') value |= static_cast<std::uint32_t>(c - '0');
      else if (c >= 'a' && c <= 'f') value |= static_cast<std::uint32_t>(c - 'a' + 10);
      else if (c >= 'A' && c <= 'F') value |= static_cast<std::uint32_t>(c - 'A' + 10);
      else fail("invalid \\uXXXX escape");
    }
    return value;
  }

  // Decodes a JSON string literal at position_ (opening quote) into UTF-8.
  std::string parse_string() {
    ++position_;
    std::string out;
    while (true) {
      if (position_ >= text_.size()) fail("unterminated string");
      const unsigned char c = static_cast<unsigned char>(text_[position_]);
      if (c == '"') {
        ++position_;
        return out;
      }
      if (c < 0x20) fail("invalid control character");
      if (c != '\\') {
        out.push_back(static_cast<char>(c));
        ++position_;
        continue;
      }
      ++position_;
      if (position_ >= text_.size()) fail("unterminated string");
      const char escape = text_[position_++];
      switch (escape) {
        case '"': out.push_back('"'); break;
        case '\\': out.push_back('\\'); break;
        case '/': out.push_back('/'); break;
        case 'b': out.push_back('\b'); break;
        case 'f': out.push_back('\f'); break;
        case 'n': out.push_back('\n'); break;
        case 'r': out.push_back('\r'); break;
        case 't': out.push_back('\t'); break;
        case 'u': {
          std::uint32_t code_point = parse_hex4();
          if (code_point >= 0xd800 && code_point <= 0xdbff &&
              text_.substr(position_).starts_with("\\u")) {
            const std::size_t saved = position_;
            position_ += 2;
            const std::uint32_t low = parse_hex4();
            if (low >= 0xdc00 && low <= 0xdfff)
              code_point = 0x10000 + (((code_point - 0xd800) << 10) | (low - 0xdc00));
            else
              position_ = saved;
          }
          append_utf8(out, code_point);
          break;
        }
        default:
          fail("invalid escape");
      }
    }
  }

  static void dump(const Node& node, std::string& out) {
    switch (node.kind) {
      case Node::Kind::Scalar:
        out += node.scalar;
        return;
      case Node::Kind::Array:
        out += '[';
        for (std::size_t i = 0; i < node.items.size(); ++i) {
          if (i) out += ", ";
          dump(node.items[i], out);
        }
        out += ']';
        return;
      case Node::Kind::Object:
        out += '{';
        for (std::size_t i = 0; i < node.members.size(); ++i) {
          if (i) out += ", ";
          out += quote_json(node.members[i].first);
          out += ": ";
          dump(node.members[i].second, out);
        }
        out += '}';
        return;
    }
  }

  bool allow_constants_ = true;
  std::string_view text_;
  std::size_t position_ = 0;
};

// Python str.rstrip(chars): strips trailing code points that belong to `chars`.
inline std::string_view python_rstrip_chars(std::string_view text,
                                            std::string_view chars) {
  std::vector<std::string_view> code_points;
  for (std::size_t i = 0; i < chars.size();) {
    const unsigned char c = static_cast<unsigned char>(chars[i]);
    const std::size_t length = c < 0x80 ? 1 : c < 0xe0 ? 2 : c < 0xf0 ? 3 : 4;
    code_points.push_back(chars.substr(i, length));
    i += length;
  }
  while (true) {
    bool stripped = false;
    for (const std::string_view cp : code_points)
      if (text.ends_with(cp)) {
        text.remove_suffix(cp.size());
        stripped = true;
        break;
      }
    if (!stripped) return text;
  }
}

// Python str.rstrip().
inline std::string_view python_rstrip(std::string_view text) {
  std::size_t end = text.size();
  while (end > 0) {
    bool stripped = false;
    for (const std::size_t length : {std::size_t{1}, std::size_t{2}, std::size_t{3}}) {
      if (end >= length && python_space_length(text.substr(0, end), end - length) == length) {
        end -= length;
        stripped = true;
        break;
      }
    }
    if (!stripped) break;
  }
  return text.substr(0, end);
}

// Best-effort equivalent of partial_json_parser.loads(text, Allow.ALL):
// completes an incomplete JSON document so that it parses. Only intermediate
// streaming deltas depend on this; the final arguments never do.
inline std::string complete_partial_json(std::string_view text) {
  std::string out;
  std::vector<char> stack;  // '{' or '['
  bool in_string = false;
  bool escaped = false;
  // Tracks whether the current container position expects a value after ':'
  // or ',' so a dangling separator can be repaired.
  std::vector<char> last;  // last significant token kind per container
  std::size_t i = 0;
  while (i < text.size()) {
    const char c = text[i];
    if (in_string) {
      if (escaped) {
        if (c == 'u') {
          if (i + 4 < text.size() + 0 && i + 4 <= text.size() - 1) {
            out.push_back(c);
            escaped = false;
            ++i;
            continue;
          }
          // incomplete \u escape: drop the backslash already emitted
          out.pop_back();
          break;
        }
        out.push_back(c);
        escaped = false;
      } else if (c == '\\') {
        out.push_back(c);
        escaped = true;
      } else if (c == '"') {
        out.push_back(c);
        in_string = false;
        if (!last.empty()) last.back() = 'v';
      } else {
        out.push_back(c);
      }
      ++i;
      continue;
    }
    if (c == '"') {
      in_string = true;
      out.push_back(c);
    } else if (c == '{' || c == '[') {
      stack.push_back(c);
      last.push_back('o');
      out.push_back(c);
    } else if (c == '}' || c == ']') {
      if (!stack.empty()) {
        stack.pop_back();
        last.pop_back();
      }
      if (!last.empty()) last.back() = 'v';
      out.push_back(c);
    } else if (c == ':' || c == ',') {
      if (!last.empty()) last.back() = c;
      out.push_back(c);
    } else if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
      out.push_back(c);
    } else {
      // literal or number token
      std::size_t j = i;
      while (j < text.size() && text[j] != ',' && text[j] != '}' &&
             text[j] != ']' && text[j] != ' ' && text[j] != '\n' &&
             text[j] != '\r' && text[j] != '\t')
        ++j;
      const std::string_view token = text.substr(i, j - i);
      std::string repaired(token);
      const bool complete = j < text.size();
      if (!complete) {
        if (std::string_view("true").starts_with(token)) repaired = "true";
        else if (std::string_view("false").starts_with(token)) repaired = "false";
        else if (std::string_view("null").starts_with(token)) repaired = "null";
        else {
          while (!repaired.empty() &&
                 (repaired.back() == '.' || repaired.back() == 'e' ||
                  repaired.back() == 'E' || repaired.back() == '-' ||
                  repaired.back() == '+'))
            repaired.pop_back();
          if (repaired.empty() || repaired == "-") repaired.clear();
        }
      }
      if (!repaired.empty() && !last.empty()) last.back() = 'v';
      out += repaired;
      i = j;
      continue;
    }
    ++i;
  }
  if (escaped) out.pop_back();
  if (in_string) out.push_back('"');
  while (!stack.empty()) {
    const char open = stack.back();
    stack.pop_back();
    const char state = last.back();
    last.pop_back();
    if (state == ':') out += "null";
    if (state == ',') {
      // trailing separator: drop it
      std::size_t k = out.size();
      while (k > 0 && (out[k - 1] == ' ' || out[k - 1] == '\n' ||
                       out[k - 1] == '\r' || out[k - 1] == '\t'))
        --k;
      if (k > 0 && out[k - 1] == ',') out.erase(k - 1);
    }
    if (open == '{' && state == 'v') {
      // a dangling key ("k") without ':' → drop it
      std::size_t k = out.size();
      while (k > 0 && (out[k - 1] == ' ' || out[k - 1] == '\n' ||
                       out[k - 1] == '\r' || out[k - 1] == '\t'))
        --k;
      // find whether the last value is a key (preceded by '{' or ',')
      if (k > 0 && out[k - 1] == '"') {
        std::size_t q = k - 1;
        while (q > 0 && !(out[q - 1] == '"' && (q < 2 || out[q - 2] != '\\'))) --q;
        std::size_t p = q > 0 ? q - 1 : 0;
        while (p > 0 && (out[p - 1] == ' ' || out[p - 1] == '\n' ||
                         out[p - 1] == '\r' || out[p - 1] == '\t'))
          --p;
        if (p > 0 && (out[p - 1] == '{' || out[p - 1] == ',')) {
          out.erase(out[p - 1] == ',' ? p - 1 : p);
        }
      }
    }
    out.push_back(open == '{' ? '}' : ']');
  }
  return out;
}

} // namespace detail

} // namespace qvac_grid
