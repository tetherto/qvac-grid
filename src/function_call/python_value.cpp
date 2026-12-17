#include "qvac_grid/function_call/python_value.h"

#include "qvac_grid/entrypoints/http_serving.h"
#include "qvac_grid/utils/python_json.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace qvac_grid::detail {
namespace {

[[noreturn]] void reject(const char *reason) { throw PyValueError(reason); }

bool is_digit(char c) { return c >= '0' && c <= '9'; }
bool is_hex(char c) {
  return is_digit(c) || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}
bool is_identifier_byte(char c) {
  const auto u = static_cast<unsigned char>(c);
  return is_digit(c) || c == '_' || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || u >= 0x80;
}

void append_utf8(std::string &out, std::uint32_t code_point) {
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

// Decimal digits without separators, sign and leading zeros removed: the
// canonical text of an int.
std::string canonical_decimal(bool negative, std::string_view digits) {
  std::size_t first = 0;
  while (first + 1 < digits.size() && digits[first] == '0') ++first;
  std::string out(digits.substr(first));
  if (out.empty()) out = "0";
  if (negative && out != "0") out.insert(out.begin(), '-');
  return out;
}

// Digits of an integer literal in another base, as decimal text.
std::string decimal_of_base(std::string_view digits, unsigned base) {
  std::vector<unsigned> decimal{0};  // little-endian base-10 digits
  for (const char c : digits) {
    unsigned carry = is_digit(c) ? static_cast<unsigned>(c - '0')
                                 : static_cast<unsigned>((c | 0x20) - 'a' + 10);
    for (unsigned &d : decimal) {
      const unsigned value = d * base + carry;
      d = value % 10;
      carry = value / 10;
    }
    while (carry) {
      decimal.push_back(carry % 10);
      carry /= 10;
    }
  }
  std::string out;
  for (auto it = decimal.rbegin(); it != decimal.rend(); ++it)
    out.push_back(static_cast<char>('0' + *it));
  return canonical_decimal(false, out);
}

// Numeric value of Bool, Int or Float for cross-kind comparison.
bool numeric(const PyValue &value) {
  return value.kind == PyValue::Kind::Bool || value.kind == PyValue::Kind::Int ||
         value.kind == PyValue::Kind::Float;
}

bool numeric_equal(const PyValue &left, const PyValue &right) {
  const auto as_int_text = [](const PyValue &v) -> std::optional<std::string> {
    if (v.kind == PyValue::Kind::Bool) return std::string(v.boolean ? "1" : "0");
    if (v.kind == PyValue::Kind::Int) return v.text;
    return std::nullopt;
  };
  const auto l = as_int_text(left), r = as_int_text(right);
  if (l && r) return *l == *r;
  const double lv = l ? std::strtod(l->c_str(), nullptr) : left.number;
  const double rv = r ? std::strtod(r->c_str(), nullptr) : right.number;
  return lv == rv;
}

bool hashable(const PyValue &value) {
  switch (value.kind) {
    case PyValue::Kind::List:
    case PyValue::Kind::Dict:
    case PyValue::Kind::Set:
      return false;
    case PyValue::Kind::Tuple:
      for (const auto &item : value.items)
        if (!hashable(item)) return false;
      return true;
    default:
      return true;
  }
}

// ---- json.loads -------------------------------------------------------------

class JsonDecoder {
 public:
  explicit JsonDecoder(std::string_view text) : text_(text) {}

  PyValue document() {
    skip();
    PyValue value = parse_value();
    skip();
    if (at_ != text_.size()) reject("Extra data");
    return value;
  }

 private:
  void skip() {
    while (at_ < text_.size() &&
           (text_[at_] == ' ' || text_[at_] == '\t' || text_[at_] == '\n' || text_[at_] == '\r'))
      ++at_;
  }

  PyValue parse_value() {
    if (at_ >= text_.size()) reject("Expecting value");
    const char c = text_[at_];
    if (c == '{') {
      ++at_;
      PyValue object;
      object.kind = PyValue::Kind::Dict;
      skip();
      if (at_ < text_.size() && text_[at_] == '}') {
        ++at_;
        return object;
      }
      while (true) {
        skip();
        if (at_ >= text_.size() || text_[at_] != '"') reject("Expecting property name");
        PyValue key = PyValue::of_str(parse_string());
        skip();
        if (at_ >= text_.size() || text_[at_] != ':') reject("Expecting ':' delimiter");
        ++at_;
        skip();
        PyValue value = parse_value();
        object.set(std::move(key), std::move(value));
        skip();
        if (at_ >= text_.size()) reject("Expecting ',' delimiter");
        if (text_[at_] == ',') {
          ++at_;
          continue;
        }
        if (text_[at_] == '}') {
          ++at_;
          return object;
        }
        reject("Expecting ',' delimiter");
      }
    }
    if (c == '[') {
      ++at_;
      PyValue array;
      array.kind = PyValue::Kind::List;
      skip();
      if (at_ < text_.size() && text_[at_] == ']') {
        ++at_;
        return array;
      }
      while (true) {
        skip();
        array.items.push_back(parse_value());
        skip();
        if (at_ >= text_.size()) reject("Expecting ',' delimiter");
        if (text_[at_] == ',') {
          ++at_;
          continue;
        }
        if (text_[at_] == ']') {
          ++at_;
          return array;
        }
        reject("Expecting ',' delimiter");
      }
    }
    if (c == '"') return PyValue::of_str(parse_string());
    const std::string_view rest = text_.substr(at_);
    if (rest.starts_with("null")) return at_ += 4, PyValue::none();
    if (rest.starts_with("true")) return at_ += 4, PyValue::of_bool(true);
    if (rest.starts_with("false")) return at_ += 5, PyValue::of_bool(false);
    if (rest.starts_with("NaN")) return at_ += 3, PyValue::of_float(std::nan(""));
    if (rest.starts_with("Infinity")) return at_ += 8, PyValue::of_float(INFINITY);
    if (rest.starts_with("-Infinity")) return at_ += 9, PyValue::of_float(-INFINITY);
    return parse_number();
  }

  PyValue parse_number() {
    const std::size_t start = at_;
    if (at_ < text_.size() && text_[at_] == '-') ++at_;
    if (at_ >= text_.size()) reject("Expecting value");
    if (text_[at_] == '0') {
      ++at_;
    } else if (text_[at_] >= '1' && text_[at_] <= '9') {
      while (at_ < text_.size() && is_digit(text_[at_])) ++at_;
    } else {
      reject("Expecting value");
    }
    const std::size_t integer_end = at_;
    bool is_float = false;
    if (at_ + 1 < text_.size() && text_[at_] == '.' && is_digit(text_[at_ + 1])) {
      is_float = true;
      at_ += 2;
      while (at_ < text_.size() && is_digit(text_[at_])) ++at_;
    }
    if (at_ < text_.size() && (text_[at_] == 'e' || text_[at_] == 'E')) {
      std::size_t probe = at_ + 1;
      if (probe < text_.size() && (text_[probe] == '+' || text_[probe] == '-')) ++probe;
      if (probe < text_.size() && is_digit(text_[probe])) {
        is_float = true;
        at_ = probe;
        while (at_ < text_.size() && is_digit(text_[at_])) ++at_;
      }
    }
    if (!is_float) {
      const bool negative = text_[start] == '-';
      return PyValue::of_int(canonical_decimal(
          negative, text_.substr(start + (negative ? 1 : 0), integer_end - start - (negative ? 1 : 0))));
    }
    const std::string literal(text_.substr(start, at_ - start));
    return PyValue::of_float(std::strtod(literal.c_str(), nullptr));
  }

  std::uint32_t hex4() {
    if (at_ + 4 > text_.size()) reject("Invalid \\uXXXX escape");
    std::uint32_t value = 0;
    for (int i = 0; i < 4; ++i) {
      const char c = text_[at_++];
      if (!is_hex(c)) reject("Invalid \\uXXXX escape");
      value = value * 16 + static_cast<std::uint32_t>(
                               is_digit(c) ? c - '0' : (c | 0x20) - 'a' + 10);
    }
    return value;
  }

  std::string parse_string() {
    ++at_;
    std::string out;
    while (true) {
      if (at_ >= text_.size()) reject("Unterminated string");
      const auto c = static_cast<unsigned char>(text_[at_]);
      if (c == '"') {
        ++at_;
        return out;
      }
      if (c < 0x20) reject("Invalid control character");
      if (c != '\\') {
        out.push_back(static_cast<char>(c));
        ++at_;
        continue;
      }
      ++at_;
      if (at_ >= text_.size()) reject("Unterminated string");
      switch (text_[at_++]) {
        case '"': out.push_back('"'); break;
        case '\\': out.push_back('\\'); break;
        case '/': out.push_back('/'); break;
        case 'b': out.push_back('\b'); break;
        case 'f': out.push_back('\f'); break;
        case 'n': out.push_back('\n'); break;
        case 'r': out.push_back('\r'); break;
        case 't': out.push_back('\t'); break;
        case 'u': {
          std::uint32_t code_point = hex4();
          if (code_point >= 0xd800 && code_point <= 0xdbff &&
              text_.substr(at_).starts_with("\\u")) {
            const std::size_t saved = at_;
            at_ += 2;
            const std::uint32_t low = hex4();
            if (low >= 0xdc00 && low <= 0xdfff)
              code_point = 0x10000 + (((code_point - 0xd800) << 10) | (low - 0xdc00));
            else
              at_ = saved;
          }
          append_utf8(out, code_point);
          break;
        }
        default:
          reject("Invalid \\escape");
      }
    }
  }

  std::string_view text_;
  std::size_t at_ = 0;
};

// ---- ast.literal_eval -------------------------------------------------------

class LiteralParser {
 public:
  explicit LiteralParser(std::string_view text) : text_(text) {
    while (!text_.empty() && (text_.front() == ' ' || text_.front() == '\t'))
      text_.remove_prefix(1);
  }

  PyValue expression() {
    skip_layout(true);
    if (at_ >= text_.size()) reject("unexpected EOF");
    PyValue first = element();
    skip_layout(false);
    if (peek() == ',') {
      PyValue tuple;
      tuple.kind = PyValue::Kind::Tuple;
      tuple.items.push_back(std::move(first));
      while (peek() == ',') {
        ++at_;
        skip_layout(false);
        if (at_ >= text_.size() || at_newline()) break;
        tuple.items.push_back(element());
        skip_layout(false);
      }
      first = std::move(tuple);
    }
    // The end of the logical line: only blank lines and comments may follow.
    skip_layout(true);
    if (at_ != text_.size()) reject("invalid syntax");
    return first;
  }

 private:
  [[nodiscard]] char peek() const { return at_ < text_.size() ? text_[at_] : '\0'; }
  [[nodiscard]] bool at_newline() const { return peek() == '\n' || peek() == '\r'; }

  // Whitespace, comments and line continuations; newlines too inside
  // brackets or when `newlines` is set.
  void skip_layout(bool newlines) {
    while (at_ < text_.size()) {
      const char c = text_[at_];
      if (c == ' ' || c == '\t' || c == '\f') {
        ++at_;
      } else if (c == '#') {
        while (at_ < text_.size() && text_[at_] != '\n' && text_[at_] != '\r') ++at_;
      } else if (c == '\\' && at_ + 1 < text_.size() &&
                 (text_[at_ + 1] == '\n' || text_[at_ + 1] == '\r')) {
        at_ += text_[at_ + 1] == '\r' && at_ + 2 < text_.size() && text_[at_ + 2] == '\n' ? 3 : 2;
        if (at_ >= text_.size()) reject("unexpected EOF");
      } else if ((c == '\n' || c == '\r') && (newlines || depth_ > 0)) {
        ++at_;
      } else {
        break;
      }
    }
  }

  void expect(char c) {
    skip_layout(false);
    if (peek() != c) reject("invalid syntax");
    ++at_;
  }

  // One element: a signed number (optionally plus/minus an imaginary
  // number), a string, a constant name, or a container.
  PyValue element() {
    skip_layout(false);
    const char c = peek();
    if (c == '+' || c == '-') {
      ++at_;
      skip_layout(false);
      PyValue operand = number_atom();
      if (operand.kind == PyValue::Kind::Opaque) {
        // A signed complex number has no JSON value either way.
      } else if (c == '-') {
        negate(operand);
      }
      return maybe_complex(std::move(operand));
    }
    return maybe_complex(atom());
  }

  // left +/- imaginary: valid only for an int or float left operand.
  PyValue maybe_complex(PyValue left) {
    skip_layout(false);
    if (peek() != '+' && peek() != '-') return left;
    ++at_;
    skip_layout(false);
    PyValue right = atom();
    if (!right.text.empty() && right.kind == PyValue::Kind::Opaque && right.text == "complex" &&
        (left.kind == PyValue::Kind::Int || left.kind == PyValue::Kind::Float)) {
      PyValue result;
      result.kind = PyValue::Kind::Opaque;
      result.text = "complex";
      return result;
    }
    reject("malformed node or string");
  }

  static void negate(PyValue &value) {
    if (value.kind == PyValue::Kind::Int) {
      if (value.text != "0") value.text = value.text.front() == '-' ? value.text.substr(1) : "-" + value.text;
    } else if (value.kind == PyValue::Kind::Float) {
      value.number = -value.number;
    }
  }

  // A number, possibly parenthesized (parentheses add no node).
  PyValue number_atom() {
    skip_layout(false);
    if (peek() == '(') {
      ++at_;
      ++depth_;
      PyValue inner = number_atom();
      skip_layout(false);
      if (peek() != ')') reject("malformed node or string");
      ++at_;
      --depth_;
      return inner;
    }
    if (is_digit(peek()) || (peek() == '.' && at_ + 1 < text_.size() && is_digit(text_[at_ + 1])))
      return number();
    // Any other operand (a string, a name, a container, a nested sign) is
    // not a numeric constant.
    reject("malformed node or string");
  }

  PyValue atom() {
    skip_layout(false);
    const char c = peek();
    if (c == '\0') reject("unexpected EOF");
    if (is_digit(c) || (c == '.' && at_ + 1 < text_.size() && is_digit(text_[at_ + 1])))
      return number();
    if (c == '.' && text_.substr(at_).starts_with("...")) {
      at_ += 3;
      PyValue ellipsis;
      ellipsis.kind = PyValue::Kind::Opaque;
      ellipsis.text = "ellipsis";
      return ellipsis;
    }
    if (c == '\'' || c == '"') return strings();
    if (c == '[') return list();
    if (c == '(') return parenthesized();
    if (c == '{') return braces();
    if (is_identifier_byte(c)) return name_or_prefixed_string();
    reject("invalid syntax");
  }

  PyValue name_or_prefixed_string() {
    std::size_t end = at_;
    while (end < text_.size() && is_identifier_byte(text_[end])) ++end;
    const std::string_view name = text_.substr(at_, end - at_);
    if (end < text_.size() && (text_[end] == '\'' || text_[end] == '"') && name.size() <= 2) {
      std::string lower(name);
      for (char &ch : lower) ch = static_cast<char>(ch | 0x20);
      if (lower == "r" || lower == "u" || lower == "b" || lower == "br" || lower == "rb" ||
          lower == "f" || lower == "fr" || lower == "rf")
        return strings();
    }
    at_ = end;
    if (name == "True") return PyValue::of_bool(true);
    if (name == "False") return PyValue::of_bool(false);
    if (name == "None") return PyValue::none();
    skip_layout(false);
    if (name == "set" && peek() == '(') {
      ++at_;
      skip_layout(true);
      if (peek() == ')') {
        ++at_;
        PyValue set;
        set.kind = PyValue::Kind::Set;
        return set;
      }
    }
    reject("malformed node or string");
  }

  // Adjacent string literals concatenate; str and bytes cannot mix.
  PyValue strings() {
    std::string text;
    int kind = 0;  // 1 str, 2 bytes
    bool formatted = false;
    while (true) {
      skip_layout(false);
      const std::size_t start = at_;
      std::size_t prefix_end = at_;
      while (prefix_end < text_.size() && is_identifier_byte(text_[prefix_end]) &&
             prefix_end - at_ < 3)
        ++prefix_end;
      if (prefix_end >= text_.size() || (text_[prefix_end] != '\'' && text_[prefix_end] != '"')) {
        at_ = start;
        break;
      }
      std::string prefix(text_.substr(at_, prefix_end - at_));
      for (char &ch : prefix) ch = static_cast<char>(ch | 0x20);
      if (!(prefix.empty() || prefix == "r" || prefix == "u" || prefix == "b" ||
            prefix == "br" || prefix == "rb" || prefix == "f" || prefix == "fr" ||
            prefix == "rf")) {
        at_ = start;
        break;
      }
      const bool raw = prefix.find('r') != std::string::npos;
      const bool bytes = prefix.find('b') != std::string::npos;
      formatted |= prefix.find('f') != std::string::npos;
      const int this_kind = bytes ? 2 : 1;
      if (kind != 0 && kind != this_kind) reject("cannot mix bytes and nonbytes literals");
      kind = this_kind;
      at_ = prefix_end;
      text += string_body(raw, bytes);
    }
    if (formatted) reject("malformed node or string");
    if (kind == 2) {
      PyValue bytes;
      bytes.kind = PyValue::Kind::Opaque;
      bytes.text = "bytes";
      return bytes;
    }
    return PyValue::of_str(std::move(text));
  }

  std::string string_body(bool raw, bool bytes) {
    const char quote = text_[at_];
    const bool triple = text_.substr(at_).starts_with(std::string(3, quote));
    at_ += triple ? 3 : 1;
    std::string out;
    while (true) {
      if (at_ >= text_.size()) reject("unterminated string literal");
      const char c = text_[at_];
      if (c == quote && (!triple || text_.substr(at_).starts_with(std::string(3, quote)))) {
        at_ += triple ? 3 : 1;
        return out;
      }
      if ((c == '\n' || c == '\r') && !triple) reject("unterminated string literal");
      if (c != '\\') {
        out.push_back(c);
        ++at_;
        continue;
      }
      if (at_ + 1 >= text_.size()) reject("unterminated string literal");
      const char e = text_[at_ + 1];
      if (raw) {
        // The backslash stays; it only stops the next quote from ending
        // the literal.
        out.push_back('\\');
        out.push_back(e);
        at_ += 2;
        continue;
      }
      at_ += 2;
      switch (e) {
        case '\n': break;
        case '\r':
          if (peek() == '\n') ++at_;
          break;
        case '\\': out.push_back('\\'); break;
        case '\'': out.push_back('\''); break;
        case '"': out.push_back('"'); break;
        case 'a': out.push_back('\a'); break;
        case 'b': out.push_back('\b'); break;
        case 'f': out.push_back('\f'); break;
        case 'n': out.push_back('\n'); break;
        case 'r': out.push_back('\r'); break;
        case 't': out.push_back('\t'); break;
        case 'v': out.push_back('\v'); break;
        case 'x': {
          if (at_ + 2 > text_.size() || !is_hex(text_[at_]) || !is_hex(text_[at_ + 1]))
            reject("truncated \\xXX escape");
          const unsigned value = static_cast<unsigned>(std::strtoul(std::string(text_.substr(at_, 2)).c_str(), nullptr, 16));
          at_ += 2;
          if (bytes) out.push_back(static_cast<char>(value));
          else append_utf8(out, value);
          break;
        }
        case 'u':
        case 'U': {
          if (bytes) {
            out.push_back('\\');
            out.push_back(e);
            break;
          }
          const std::size_t width = e == 'u' ? 4 : 8;
          if (at_ + width > text_.size()) reject("truncated \\uXXXX escape");
          for (std::size_t i = 0; i < width; ++i)
            if (!is_hex(text_[at_ + i])) reject("truncated \\uXXXX escape");
          const unsigned long value = std::strtoul(std::string(text_.substr(at_, width)).c_str(), nullptr, 16);
          if (value > 0x10ffff) reject("illegal Unicode character");
          at_ += width;
          append_utf8(out, static_cast<std::uint32_t>(value));
          break;
        }
        case 'N':
          // Named escapes need the Unicode name table.
          reject("unsupported \\N escape");
        default:
          if (e >= '0' && e <= '7') {
            unsigned value = static_cast<unsigned>(e - '0');
            for (int i = 0; i < 2 && peek() >= '0' && peek() <= '7'; ++i)
              value = value * 8 + static_cast<unsigned>(text_[at_++] - '0');
            if (bytes) out.push_back(static_cast<char>(value & 0xff));
            else append_utf8(out, value);
          } else {
            out.push_back('\\');
            out.push_back(e);
          }
      }
    }
  }

  // Digits with single underscores between them.
  std::string digit_part(bool (*valid)(char)) {
    std::string digits;
    if (!valid(peek())) reject("invalid syntax");
    while (true) {
      digits.push_back(text_[at_++]);
      if (peek() == '_') {
        if (at_ + 1 >= text_.size() || !valid(text_[at_ + 1])) reject("invalid decimal literal");
        ++at_;
        continue;
      }
      if (!valid(peek())) return digits;
    }
  }

  PyValue number() {
    const auto decimal = [](char c) { return is_digit(c); };
    PyValue value;
    const char base_char =
        at_ + 1 < text_.size() ? static_cast<char>(text_[at_ + 1] | 0x20) : '\0';
    if (peek() == '0' && (base_char == 'x' || base_char == 'o' || base_char == 'b')) {
      at_ += 2;
      if (peek() == '_') ++at_;
      std::string digits;
      if (base_char == 'x') digits = digit_part([](char c) { return is_hex(c); });
      else if (base_char == 'o') digits = digit_part([](char c) { return c >= '0' && c <= '7'; });
      else digits = digit_part([](char c) { return c == '0' || c == '1'; });
      if (is_identifier_byte(peek()) || is_digit(peek())) reject("invalid literal");
      return PyValue::of_int(decimal_of_base(digits, base_char == 'x' ? 16 : base_char == 'o' ? 8 : 2));
    }
    std::string integer_digits;
    std::string literal;
    bool is_float = false;
    if (peek() != '.') {
      integer_digits = digit_part(decimal);
      literal = integer_digits;
    }
    if (peek() == '.') {
      ++at_;
      is_float = true;
      literal += '.';
      if (is_digit(peek())) literal += digit_part(decimal);
    }
    if ((peek() | 0x20) == 'e' && peek() != '\0') {
      const std::size_t saved = at_;
      std::string exponent = "e";
      ++at_;
      if (peek() == '+' || peek() == '-') exponent.push_back(text_[at_++]);
      if (is_digit(peek())) {
        exponent += digit_part(decimal);
        literal += exponent;
        is_float = true;
      } else {
        at_ = saved;
        reject("invalid decimal literal");
      }
    }
    if ((peek() | 0x20) == 'j' && peek() != '\0') {
      ++at_;
      if (is_identifier_byte(peek())) reject("invalid imaginary literal");
      value.kind = PyValue::Kind::Opaque;
      value.text = "complex";
      return value;
    }
    if (is_identifier_byte(peek())) reject("invalid decimal literal");
    if (is_float) return PyValue::of_float(std::strtod(literal.c_str(), nullptr));
    // A decimal integer may not have leading zeros unless it is all zeros.
    if (integer_digits.size() > 1 && integer_digits.front() == '0' &&
        integer_digits.find_first_not_of('0') != std::string::npos)
      reject("leading zeros in decimal integer literals are not permitted");
    return PyValue::of_int(canonical_decimal(false, integer_digits));
  }

  PyValue list() {
    ++at_;
    ++depth_;
    PyValue list;
    list.kind = PyValue::Kind::List;
    skip_layout(true);
    while (peek() != ']') {
      list.items.push_back(element());
      skip_layout(true);
      if (peek() == ',') {
        ++at_;
        skip_layout(true);
      } else if (peek() != ']') {
        reject("invalid syntax");
      }
    }
    ++at_;
    --depth_;
    return list;
  }

  PyValue parenthesized() {
    ++at_;
    ++depth_;
    skip_layout(true);
    PyValue tuple;
    tuple.kind = PyValue::Kind::Tuple;
    if (peek() == ')') {
      ++at_;
      --depth_;
      return tuple;
    }
    PyValue first = element();
    skip_layout(true);
    if (peek() == ')') {
      ++at_;
      --depth_;
      return first;
    }
    tuple.items.push_back(std::move(first));
    while (peek() == ',') {
      ++at_;
      skip_layout(true);
      if (peek() == ')') break;
      tuple.items.push_back(element());
      skip_layout(true);
    }
    if (peek() != ')') reject("invalid syntax");
    ++at_;
    --depth_;
    return tuple;
  }

  PyValue braces() {
    ++at_;
    ++depth_;
    skip_layout(true);
    if (peek() == '}') {
      ++at_;
      --depth_;
      PyValue dict;
      dict.kind = PyValue::Kind::Dict;
      return dict;
    }
    PyValue first = element();
    skip_layout(true);
    if (peek() == ':') {
      PyValue dict;
      dict.kind = PyValue::Kind::Dict;
      std::vector<std::pair<PyValue, PyValue>> entries;
      PyValue key = std::move(first);
      while (true) {
        expect(':');
        skip_layout(true);
        PyValue value = element();
        entries.emplace_back(std::move(key), std::move(value));
        skip_layout(true);
        if (peek() == ',') {
          ++at_;
          skip_layout(true);
          if (peek() == '}') break;
          key = element();
          skip_layout(true);
          continue;
        }
        if (peek() == '}') break;
        reject("invalid syntax");
      }
      ++at_;
      --depth_;
      // The dictionary is built once the whole literal has parsed.
      for (auto &[k, v] : entries) {
        if (!hashable(k)) throw PyTypeError("unhashable type");
        dict.set(std::move(k), std::move(v));
      }
      return dict;
    }
    PyValue set;
    set.kind = PyValue::Kind::Set;
    set.items.push_back(std::move(first));
    while (peek() == ',') {
      ++at_;
      skip_layout(true);
      if (peek() == '}') break;
      set.items.push_back(element());
      skip_layout(true);
    }
    if (peek() != '}') reject("invalid syntax");
    ++at_;
    --depth_;
    for (const auto &item : set.items)
      if (!hashable(item)) throw PyTypeError("unhashable type");
    return set;
  }

  std::string_view text_;
  std::size_t at_ = 0;
  int depth_ = 0;
};

void dump(const PyValue &value, std::string &out) {
  switch (value.kind) {
    case PyValue::Kind::None: out += "null"; return;
    case PyValue::Kind::Bool: out += value.boolean ? "true" : "false"; return;
    case PyValue::Kind::Int: out += value.text; return;
    case PyValue::Kind::Float: out += python_float_repr(value.number); return;
    case PyValue::Kind::Str: out += json::quote_string(value.text); return;
    case PyValue::Kind::List:
    case PyValue::Kind::Tuple:
      out += '[';
      for (std::size_t i = 0; i < value.items.size(); ++i) {
        if (i) out += ", ";
        dump(value.items[i], out);
      }
      out += ']';
      return;
    case PyValue::Kind::Dict:
      out += '{';
      for (std::size_t i = 0; i < value.members.size(); ++i) {
        if (i) out += ", ";
        const PyValue &key = value.members[i].first;
        switch (key.kind) {
          case PyValue::Kind::Str: out += json::quote_string(key.text); break;
          case PyValue::Kind::Int: out += '"' + key.text + '"'; break;
          case PyValue::Kind::Float: out += '"' + python_float_repr(key.number) + '"'; break;
          case PyValue::Kind::Bool: out += key.boolean ? "\"true\"" : "\"false\""; break;
          case PyValue::Kind::None: out += "\"null\""; break;
          default: throw PyTypeError("keys must be str, int, float, bool or None");
        }
        out += ": ";
        dump(value.members[i].second, out);
      }
      out += '}';
      return;
    case PyValue::Kind::Set:
    case PyValue::Kind::Opaque:
      throw PyTypeError("Object is not JSON serializable");
  }
}

// Python's str.strip() for int() and float().
std::string_view stripped(std::string_view text) { return python_strip(text); }

// Digits with single underscores between digits; the digits without them.
std::optional<std::string> underscored_digits(std::string_view text) {
  if (text.empty() || !is_digit(text.front()) || !is_digit(text.back())) return std::nullopt;
  std::string digits;
  for (std::size_t i = 0; i < text.size(); ++i) {
    if (text[i] == '_') {
      if (!is_digit(text[i + 1]) || !is_digit(text[i - 1])) return std::nullopt;
      continue;
    }
    if (!is_digit(text[i])) return std::nullopt;
    digits.push_back(text[i]);
  }
  return digits;
}

}  // namespace

PyValue PyValue::of_bool(bool value) {
  PyValue v;
  v.kind = Kind::Bool;
  v.boolean = value;
  return v;
}
PyValue PyValue::of_int(std::string decimal) {
  PyValue v;
  v.kind = Kind::Int;
  v.text = std::move(decimal);
  return v;
}
PyValue PyValue::of_float(double value) {
  PyValue v;
  v.kind = Kind::Float;
  v.number = value;
  return v;
}
PyValue PyValue::of_str(std::string value) {
  PyValue v;
  v.kind = Kind::Str;
  v.text = std::move(value);
  return v;
}

const PyValue *PyValue::find(std::string_view key) const {
  for (const auto &[k, v] : members)
    if (k.kind == Kind::Str && k.text == key) return &v;
  return nullptr;
}

void PyValue::set(PyValue key, PyValue value) {
  for (auto &[k, v] : members)
    if (py_equal(k, key)) {
      v = std::move(value);
      return;
    }
  members.emplace_back(std::move(key), std::move(value));
}

PyValue py_json_loads(std::string_view text) { return JsonDecoder(text).document(); }

std::string py_json_dumps(const PyValue &value) {
  std::string out;
  dump(value, out);
  return out;
}

PyValue py_literal_eval(std::string_view text) {
  if (text.find('\0') != std::string_view::npos) reject("source code string cannot contain null bytes");
  return LiteralParser(text).expression();
}

std::string py_str(const PyValue &value) {
  switch (value.kind) {
    case PyValue::Kind::None: return "None";
    case PyValue::Kind::Bool: return value.boolean ? "True" : "False";
    case PyValue::Kind::Int: return value.text;
    case PyValue::Kind::Float:
      if (std::isnan(value.number)) return "nan";
      if (std::isinf(value.number)) return value.number < 0 ? "-inf" : "inf";
      return python_float_repr(value.number);
    case PyValue::Kind::Str: return value.text;
    default: throw PyTypeError("str() of a container");
  }
}

std::optional<PyValue> py_int_of(std::string_view text) {
  text = stripped(text);
  bool negative = false;
  if (!text.empty() && (text.front() == '+' || text.front() == '-')) {
    negative = text.front() == '-';
    text.remove_prefix(1);
  }
  const auto digits = underscored_digits(text);
  if (!digits) return std::nullopt;
  return PyValue::of_int(canonical_decimal(negative, *digits));
}

std::optional<PyValue> py_float_of(std::string_view text) {
  text = stripped(text);
  std::string_view body = text;
  bool negative = false;
  if (!body.empty() && (body.front() == '+' || body.front() == '-')) {
    negative = body.front() == '-';
    body.remove_prefix(1);
  }
  std::string lower(body);
  for (char &c : lower) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  if (lower == "inf" || lower == "infinity") return PyValue::of_float(negative ? -INFINITY : INFINITY);
  if (lower == "nan") return PyValue::of_float(std::nan(""));
  // digits [. digits] [e [sign] digits], or . digits, with underscores
  // between digits.
  std::string literal = negative ? "-" : "";
  std::size_t at = 0;
  const auto run = [&](bool required) -> bool {
    const std::size_t start = at;
    while (at < body.size() && (is_digit(body[at]) || body[at] == '_')) ++at;
    if (at == start) return !required;
    const auto digits = underscored_digits(body.substr(start, at - start));
    if (!digits) return false;
    literal += *digits;
    return true;
  };
  const std::size_t before = at;
  if (!run(false)) return std::nullopt;
  const bool had_integer = at > before;
  if (at < body.size() && body[at] == '.') {
    ++at;
    literal += '.';
    const std::size_t fraction = at;
    if (!run(false)) return std::nullopt;
    if (!had_integer && at == fraction) return std::nullopt;
  } else if (!had_integer) {
    return std::nullopt;
  }
  if (at < body.size() && (body[at] == 'e' || body[at] == 'E')) {
    ++at;
    literal += 'e';
    if (at < body.size() && (body[at] == '+' || body[at] == '-')) literal += body[at++];
    const std::size_t exponent = at;
    if (!run(true) || at == exponent) return std::nullopt;
  }
  if (at != body.size()) return std::nullopt;
  return PyValue::of_float(std::strtod(literal.c_str(), nullptr));
}

bool py_equal(const PyValue &left, const PyValue &right) {
  if (numeric(left) && numeric(right)) return numeric_equal(left, right);
  if (left.kind != right.kind) return false;
  switch (left.kind) {
    case PyValue::Kind::None: return true;
    case PyValue::Kind::Str: return left.text == right.text;
    case PyValue::Kind::List:
    case PyValue::Kind::Tuple:
      if (left.items.size() != right.items.size()) return false;
      for (std::size_t i = 0; i < left.items.size(); ++i)
        if (!py_equal(left.items[i], right.items[i])) return false;
      return true;
    case PyValue::Kind::Set:
      if (left.items.size() != right.items.size()) return false;
      for (const auto &item : left.items) {
        bool found = false;
        for (const auto &other : right.items) found = found || py_equal(item, other);
        if (!found) return false;
      }
      return true;
    case PyValue::Kind::Dict:
      if (left.members.size() != right.members.size()) return false;
      for (const auto &[key, value] : left.members) {
        const PyValue *other = nullptr;
        for (const auto &[k, v] : right.members)
          if (py_equal(k, key)) other = &v;
        if (other == nullptr || !py_equal(value, *other)) return false;
      }
      return true;
    case PyValue::Kind::Opaque: return left.text == right.text && left.text != "complex";
    default: return false;
  }
}

PyValue py_of_json(const json::Value &value) {
  if (value.is_null()) return PyValue::none();
  if (value.is_boolean()) return PyValue::of_bool(value.boolean());
  if (value.is_integer_literal()) {
    const std::string literal = value.integer_literal();
    const bool negative = !literal.empty() && literal.front() == '-';
    return PyValue::of_int(canonical_decimal(negative, std::string_view(literal).substr(negative ? 1 : 0)));
  }
  if (value.is_number()) return PyValue::of_float(value.number());
  if (value.is_string()) return PyValue::of_str(value.string());
  if (value.is_array()) {
    PyValue list;
    list.kind = PyValue::Kind::List;
    for (const auto &item : value.array()) list.items.push_back(py_of_json(item));
    return list;
  }
  PyValue dict;
  dict.kind = PyValue::Kind::Dict;
  for (const auto &[key, member] : value.object()) dict.set(PyValue::of_str(key), py_of_json(member));
  return dict;
}

}  // namespace qvac_grid::detail
