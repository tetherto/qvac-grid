#pragma once

#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace qvac_grid::json {

inline std::string quote_string(std::string_view input) {
  constexpr char kHex[] = "0123456789abcdef";
  std::string output = "\"";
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
      } else {
        output.push_back(static_cast<char>(value));
      }
    }
  }
  output.push_back('"');
  return output;
}


class Value {
  struct IntegerOverflow { double approximate; std::string literal; };
 public:
  using Array = std::vector<Value>;
  using Object = std::map<std::string, Value, std::less<>>;

  Value() : data_(nullptr) {}
  explicit Value(std::nullptr_t) : data_(nullptr) {}
  explicit Value(bool value) : data_(value) {}
  explicit Value(double value) : data_(value) {}
  explicit Value(std::int64_t value) : data_(value) {}
  explicit Value(std::string value) : data_(std::move(value)) {}
  explicit Value(Array value) : data_(std::move(value)) {}
  explicit Value(Object value) : data_(std::move(value)) {}

  [[nodiscard]] bool is_null() const noexcept {
    return std::holds_alternative<std::nullptr_t>(data_);
  }

  [[nodiscard]] bool is_boolean() const noexcept {
    return std::holds_alternative<bool>(data_);
  }

  [[nodiscard]] bool is_number() const noexcept {
    return std::holds_alternative<double>(data_) || is_integer_literal();
  }

  [[nodiscard]] bool is_integer() const noexcept {
    return std::holds_alternative<std::int64_t>(data_);
  }

  [[nodiscard]] bool is_integer_literal() const noexcept {
    return std::holds_alternative<std::int64_t>(data_) ||
           std::holds_alternative<IntegerOverflow>(data_);
  }

  static Value overflow_integer(double approximate, std::string literal) {
    Value result;
    result.data_ = IntegerOverflow{approximate, std::move(literal)};
    return result;
  }

  // Preserve exact checkpoint metadata, including ORJSON's unsigned range,
  // without routing an overflowing integer through a rounded double.
  [[nodiscard]] std::string integer_literal() const {
    if (const auto* value = std::get_if<std::int64_t>(&data_))
      return std::to_string(*value);
    return require<IntegerOverflow>("integer literal").literal;
  }

  [[nodiscard]] bool is_string() const noexcept {
    return std::holds_alternative<std::string>(data_);
  }

  [[nodiscard]] bool is_array() const noexcept {
    return std::holds_alternative<Array>(data_);
  }

  [[nodiscard]] bool is_object() const noexcept {
    return std::holds_alternative<Object>(data_);
  }

  [[nodiscard]] const Object& object() const {
    return require<Object>("object");
  }

  [[nodiscard]] const Array& array() const {
    return require<Array>("array");
  }

  [[nodiscard]] const std::string& string() const {
    return require<std::string>("string");
  }

  [[nodiscard]] bool boolean() const {
    return require<bool>("boolean");
  }

  [[nodiscard]] double number() const {
    if (const auto* value = std::get_if<std::int64_t>(&data_))
      return static_cast<double>(*value);
    if (const auto* value = std::get_if<IntegerOverflow>(&data_))
      return value->approximate;
    return require<double>("number");
  }

  [[nodiscard]] std::int64_t integer() const {
    if (const auto* value = std::get_if<std::int64_t>(&data_))
      return *value;
    if (std::holds_alternative<IntegerOverflow>(data_))
      throw std::runtime_error("JSON integer is outside the signed 64-bit range");
    const double value = number();
    constexpr double kInt64Minimum = -9223372036854775808.0;
    constexpr double kInt64MaximumExclusive = 9223372036854775808.0;
    if (!std::isfinite(value) || std::floor(value) != value ||
        value < kInt64Minimum || value >= kInt64MaximumExclusive) {
      throw std::runtime_error("JSON value is not an integer");
    }
    return static_cast<std::int64_t>(value);
  }

  [[nodiscard]] const Value& at(std::string_view key) const {
    const auto& values = object();
    const auto iterator = values.find(key);
    if (iterator == values.end()) {
      throw std::runtime_error("Missing JSON key: " + std::string(key));
    }
    return iterator->second;
  }

 private:
  template <typename T>
  [[nodiscard]] const T& require(std::string_view expected) const {
    const auto* value = std::get_if<T>(&data_);
    if (value == nullptr) {
      throw std::runtime_error("Expected JSON " + std::string(expected));
    }
    return *value;
  }

  std::variant<std::nullptr_t, bool, double, std::int64_t, IntegerOverflow,
               std::string, Array, Object> data_;
};

class ParseError : public std::runtime_error {
 public:
  ParseError(std::size_t byte, std::string_view native, std::string python,
             std::size_t character)
      : std::runtime_error("JSON parse error at byte " + std::to_string(byte) +
                           ": " + std::string(native)),
        message(std::move(python)), position(character) {}
  std::string message;
  std::size_t position;
};

class Parser {
 public:
  // HTTP bodies use Starlette's Python json.loads dialect. Checkpoint and
  // internal JSON keep the existing strict parser by default.
  explicit Parser(std::string_view input, bool python = false) : input_(input), python_(python) {}

  [[nodiscard]] Value parse() {
    skip_space();
    Value value = parse_value();
    skip_space();
    if (position_ != input_.size()) {
      fail("unexpected trailing data", "Extra data");
    }
    return value;
  }

 private:
  [[noreturn]] void fail(std::string_view message, std::string python = "Expecting value",
                        std::size_t offset = std::string_view::npos) const {
    const auto byte = offset == std::string_view::npos ? position_ : offset;
    std::size_t character = 0;
    for (std::size_t i = 0; i < byte; ++i)
      if ((static_cast<unsigned char>(input_[i]) & 0xc0) != 0x80) ++character;
    throw ParseError(position_, message, std::move(python), character);
  }

  void skip_space() {
    while (position_ < input_.size()) {
      const char value = input_[position_];
      if (value != ' ' && value != '\n' && value != '\r' && value != '\t') {
        break;
      }
      ++position_;
    }
  }

  char take() {
    if (position_ == input_.size()) {
      fail("unexpected end of input");
    }
    return input_[position_++];
  }

  void expect(char expected) {
    if (python_ && (position_ == input_.size() || input_[position_] != expected))
      fail("unexpected character", std::string("Expecting '") + expected + "' delimiter");
    if (take() != expected) {
      fail("unexpected character");
    }
  }

  bool consume(char expected) {
    if (position_ < input_.size() && input_[position_] == expected) {
      ++position_;
      return true;
    }
    return false;
  }

  Value parse_value() {
    if (position_ == input_.size()) {
      fail("expected a value");
    }
    if (python_) {
      for (const auto literal : {std::string_view("NaN"), std::string_view("Infinity"), std::string_view("-Infinity")})
        if (input_.substr(position_, literal.size()) == literal) {
          position_ += literal.size();
          return Value(literal == "NaN" ? NAN : literal == "Infinity" ? INFINITY : -INFINITY);
        }
    }
    switch (input_[position_]) {
      case '{':
        return parse_object();
      case '[':
        return parse_array();
      case '"':
        return Value(parse_string());
      case 't':
        parse_literal("true");
        return Value(true);
      case 'f':
        parse_literal("false");
        return Value(false);
      case 'n':
        parse_literal("null");
        return Value(nullptr);
      default:
        if (input_[position_] == '-' ||
            (input_[position_] >= '0' && input_[position_] <= '9')) {
          return parse_number();
        }
        fail("expected a value");
    }
  }

  Value parse_object() {
    expect('{');
    skip_space();
    Value::Object result;
    if (consume('}')) {
      return Value(std::move(result));
    }
    while (true) {
      if (position_ == input_.size() || input_[position_] != '"') {
        fail("expected an object key", "Expecting property name enclosed in double quotes");
      }
      std::string key = parse_string();
      skip_space();
      expect(':');
      skip_space();
      auto value = parse_value();
      if (python_) result.insert_or_assign(std::move(key), std::move(value));
      else if (!result.emplace(std::move(key), std::move(value)).second)
        fail("duplicate object key");
      skip_space();
      if (consume('}')) {
        break;
      }
      expect(',');
      skip_space();
    }
    return Value(std::move(result));
  }

  Value parse_array() {
    expect('[');
    skip_space();
    Value::Array result;
    if (consume(']')) {
      return Value(std::move(result));
    }
    while (true) {
      result.emplace_back(parse_value());
      skip_space();
      if (consume(']')) {
        break;
      }
      expect(',');
      skip_space();
    }
    return Value(std::move(result));
  }

  static int hex_digit(char value) {
    if (value >= '0' && value <= '9') {
      return value - '0';
    }
    if (value >= 'a' && value <= 'f') {
      return 10 + value - 'a';
    }
    if (value >= 'A' && value <= 'F') {
      return 10 + value - 'A';
    }
    return -1;
  }

  std::uint32_t parse_code_unit() {
    const auto escape = position_ - 1;
    std::uint32_t result = 0;
    for (int index = 0; index < 4; ++index) {
      if (python_ && (position_ == input_.size() || hex_digit(input_[position_]) < 0))
        fail("invalid Unicode escape", "Invalid \\uXXXX escape", escape);
      const int digit = hex_digit(take());
      if (digit < 0) {
        fail("invalid Unicode escape");
      }
      result = (result << 4U) | static_cast<std::uint32_t>(digit);
    }
    return result;
  }

  static void append_utf8(std::string& output, std::uint32_t codepoint) {
    if (codepoint <= 0x7fU) {
      output.push_back(static_cast<char>(codepoint));
    } else if (codepoint <= 0x7ffU) {
      output.push_back(static_cast<char>(0xc0U | (codepoint >> 6U)));
      output.push_back(static_cast<char>(0x80U | (codepoint & 0x3fU)));
    } else if (codepoint <= 0xffffU) {
      output.push_back(static_cast<char>(0xe0U | (codepoint >> 12U)));
      output.push_back(static_cast<char>(0x80U | ((codepoint >> 6U) & 0x3fU)));
      output.push_back(static_cast<char>(0x80U | (codepoint & 0x3fU)));
    } else {
      output.push_back(static_cast<char>(0xf0U | (codepoint >> 18U)));
      output.push_back(static_cast<char>(0x80U | ((codepoint >> 12U) & 0x3fU)));
      output.push_back(static_cast<char>(0x80U | ((codepoint >> 6U) & 0x3fU)));
      output.push_back(static_cast<char>(0x80U | (codepoint & 0x3fU)));
    }
  }

  std::string parse_string() {
    const auto start = position_;
    expect('"');
    std::string result;
    while (true) {
      if (python_ && position_ == input_.size())
        fail("unexpected end of input", "Unterminated string starting at", start);
      const unsigned char value = static_cast<unsigned char>(take());
      if (value == '"') {
        return result;
      }
      if (value < 0x20U) {
        fail("unescaped control character", "Invalid control character at", position_ - 1);
      }
      if (value != '\\') {
        result.push_back(static_cast<char>(value));
        continue;
      }
      if (python_ && position_ == input_.size())
        fail("unexpected end of input", "Unterminated string starting at", start);
      switch (take()) {
        case '"': result.push_back('"'); break;
        case '\\': result.push_back('\\'); break;
        case '/': result.push_back('/'); break;
        case 'b': result.push_back('\b'); break;
        case 'f': result.push_back('\f'); break;
        case 'n': result.push_back('\n'); break;
        case 'r': result.push_back('\r'); break;
        case 't': result.push_back('\t'); break;
        case 'u': {
          std::uint32_t codepoint = parse_code_unit();
          if (codepoint >= 0xd800U && codepoint <= 0xdbffU) {
            if (take() != '\\' || take() != 'u') {
              fail("missing low surrogate");
            }
            const std::uint32_t low = parse_code_unit();
            if (low < 0xdc00U || low > 0xdfffU) {
              fail("invalid low surrogate");
            }
            codepoint = 0x10000U + ((codepoint - 0xd800U) << 10U) +
                        (low - 0xdc00U);
          } else if (codepoint >= 0xdc00U && codepoint <= 0xdfffU) {
            fail("unexpected low surrogate");
          }
          append_utf8(result, codepoint);
          break;
        }
        default:
          fail("invalid string escape", "Invalid \\escape", position_ - 2);
      }
    }
  }

  Value parse_number() {
    const std::size_t start = position_;
    consume('-');
    if (consume('0')) {
      if (!python_ && position_ < input_.size() && input_[position_] >= '0' &&
          input_[position_] <= '9') {
        fail("leading zero in number");
      }
    } else {
      if (position_ == input_.size() || input_[position_] < '1' ||
          input_[position_] > '9') {
        fail("invalid number", "Expecting value", start);
      }
      while (position_ < input_.size() && input_[position_] >= '0' &&
             input_[position_] <= '9') {
        ++position_;
      }
    }
    if ((!python_ || (position_ + 1 < input_.size() && input_[position_ + 1] >= '0' && input_[position_ + 1] <= '9')) && consume('.')) {
      if (position_ == input_.size() || input_[position_] < '0' ||
          input_[position_] > '9') {
        fail("invalid fractional number");
      }
      while (position_ < input_.size() && input_[position_] >= '0' &&
             input_[position_] <= '9') {
        ++position_;
      }
    }
    if (position_ < input_.size() &&
        (input_[position_] == 'e' || input_[position_] == 'E')) {
      const auto exponent = position_;
      ++position_;
      if (position_ < input_.size() &&
          (input_[position_] == '+' || input_[position_] == '-')) {
        ++position_;
      }
      if (position_ == input_.size() || input_[position_] < '0' ||
          input_[position_] > '9') {
        if (python_) position_ = exponent;
        else fail("invalid exponent");
      }
      while (position_ < input_.size() && input_[position_] >= '0' &&
             input_[position_] <= '9') {
        ++position_;
      }
    }

    const std::string token(input_.substr(start, position_ - start));
    const bool integer_literal = token.find_first_of(".eE") == std::string::npos;
    if (integer_literal) {
      std::int64_t integer;
      const auto [end, error] = std::from_chars(token.data(), token.data() + token.size(), integer);
      if (error == std::errc{} && end == token.data() + token.size())
        return Value(integer);
    }
    char* end = nullptr;
    errno = 0;
    const double value = std::strtod(token.c_str(), &end);
    if ((!python_ && errno == ERANGE) || end != token.c_str() + token.size()) {
      fail("number is out of range");
    }
    // Keep overflow distinct from a float: rounding below INT64_MIN must
    // never turn an out-of-range integer into an accepted seed or token ID.
    return integer_literal ? Value::overflow_integer(value, token) : Value(value);
  }

  void parse_literal(std::string_view literal) {
    if (input_.substr(position_, literal.size()) != literal) {
      fail("invalid literal");
    }
    position_ += literal.size();
  }

  std::string_view input_;
  std::size_t position_ = 0;
  bool python_ = false;
};

inline Value parse(std::string_view input) {
  return Parser(input).parse();
}

}  // namespace qvac_grid::json
