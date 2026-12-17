#include "qvac_grid/sampling/stop_regex.h"
#include "qvac_grid/entrypoints/http_json.h"
#include "stop_regex_cost.h"

#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>
#include <uniname.h>
#include <unistr.h>

#include <algorithm>
#include <charconv>
#include <limits>
#include <stdexcept>

namespace qvac_grid {
namespace {
constexpr std::int64_t kUnbounded = 1LL << 30;  // MAX_LEN

// The max-length walk over a parsed subpattern. Unknown Python opcodes
// contribute MAX_LEN (including assertions, backreferences, atomic/possessive
// groups).
// This is a token-window bound, not a restriction on the matched text.
class LengthParser {
 public:
  explicit LengthParser(std::string_view pattern) : pattern_(pattern) {}
  std::int64_t parse() { return branch(false); }
 private:
  std::string_view pattern_;
  std::size_t pos_ = 0;
  bool verbose_ = false;
  static std::int64_t add(std::int64_t a, std::int64_t b) {
    return a > std::numeric_limits<std::int64_t>::max() - b
               ? std::numeric_limits<std::int64_t>::max() - 1 : a + b;
  }
  void space() {
    while (verbose_ && pos_ < pattern_.size()) {
      if (std::string_view(" \t\n\r\f\v").find(pattern_[pos_]) != std::string_view::npos)
        ++pos_;
      else if (pattern_[pos_] == '#') {
        while (pos_ < pattern_.size() && pattern_[pos_] != '\n') ++pos_;
      } else break;
    }
  }
  std::int64_t branch(bool grouped) {
    std::int64_t longest = 0, total = 0;
    while (pos_ < pattern_.size()) {
      space();
      if (pos_ == pattern_.size()) break;
      if (pattern_[pos_] == ')' && grouped) { ++pos_; break; }
      if (pattern_[pos_] == '|') {
        ++pos_; longest = std::max(longest, total); total = 0; continue;
      }
      auto width = atom();
      space();
      if (pos_ < pattern_.size()) {
        const auto quantifier = pattern_[pos_];
        if (quantifier == '*' || quantifier == '+' || quantifier == '?') {
          ++pos_;
          width = quantifier == '?' ? width : kUnbounded;
          if (pos_ < pattern_.size() && pattern_[pos_] == '+') {
            width = kUnbounded; ++pos_;  // POSSESSIVE_REPEAT: unhandled
          } else if (pos_ < pattern_.size() && pattern_[pos_] == '?') ++pos_;
        } else if (quantifier == '{') {
          const auto begin = pos_++;
          const auto first = pos_;
          while (pos_ < pattern_.size() && pattern_[pos_] >= '0' && pattern_[pos_] <= '9') ++pos_;
          const auto lower_end = pos_;
          bool comma = pos_ < pattern_.size() && pattern_[pos_] == ',';
          if (comma) ++pos_;
          const auto upper = pos_;
          while (pos_ < pattern_.size() && pattern_[pos_] >= '0' && pattern_[pos_] <= '9') ++pos_;
          if (pos_ < pattern_.size() && pattern_[pos_] == '}' &&
              (lower_end != first || comma)) {
            std::int64_t count = 0;
            auto digits = comma ? pattern_.substr(upper, pos_ - upper)
                                : pattern_.substr(first, lower_end - first);
            ++pos_;
            if (comma && digits.empty()) width = kUnbounded;
            else {
              const auto result = std::from_chars(digits.data(), digits.data() + digits.size(), count);
              if (result.ec != std::errc{} || (width && count >
                    (std::numeric_limits<std::int64_t>::max() - 1) / width))
                width = std::numeric_limits<std::int64_t>::max() - 1;
              else width *= count;
            }
            if (pos_ < pattern_.size() && pattern_[pos_] == '+') {
              width = kUnbounded; ++pos_;
            } else if (pos_ < pattern_.size() && pattern_[pos_] == '?') ++pos_;
          } else pos_ = begin;
        }
      }
      total = add(total, width);
    }
    return std::max(longest, total);
  }
  std::int64_t atom() {
    const auto c = pattern_[pos_++];
    if (c == '^' || c == '$') return 0;
    if (c == '\\') {
      if (pos_ == pattern_.size()) return 1;  // compiler reports malformed input
      const auto escape = pattern_[pos_++];
      if (escape == 'N' && pos_ < pattern_.size() && pattern_[pos_] == '{') {
        while (pos_ < pattern_.size() && pattern_[pos_] != '}') ++pos_;
        if (pos_ < pattern_.size()) ++pos_;
        return 1;
      }
      if (escape == 'A' || escape == 'Z' || escape == 'b' || escape == 'B') return 0;
      if (escape >= '1' && escape <= '9') {
        const auto start = pos_ - 1;
        while (pos_ < pattern_.size() && pos_ - start < 3 && pattern_[pos_] >= '0' && pattern_[pos_] <= '9') ++pos_;
        const auto digits = pattern_.substr(start, pos_ - start);
        if (digits.size() == 3 && digits.find_first_not_of("01234567") == digits.npos) return 1;
        return kUnbounded;
      }
      const int length = escape == 'x' ? 2 : escape == 'u' ? 4 : escape == 'U' ? 8 : 0;
      pos_ = std::min(pattern_.size(), pos_ + length);
      if (escape == '0')
        for (int n = 0; n < 2 && pos_ < pattern_.size() && pattern_[pos_] >= '0' && pattern_[pos_] <= '7'; ++n) ++pos_;
      return 1;
    }
    if (c == '[') {
      const bool negated = pos_ < pattern_.size() && pattern_[pos_] == '^';
      if (negated) ++pos_;
      const auto start = pos_;
      if (pos_ < pattern_.size() && pattern_[pos_] == ']') ++pos_;
      while (pos_ < pattern_.size()) {
        const auto item = pattern_[pos_++];
        if (item == '\\' && pos_ < pattern_.size()) ++pos_;
        else if (item == ']') break;
      }
      // sre_parse folds a negated singleton to NOT_LITERAL, which is one of
      // the unhandled opcodes and therefore contributes MAX_LEN.
      if (negated && pos_ > start + 1) {
        const auto body = pattern_.substr(start, pos_ - start - 1);
        const auto lead = static_cast<unsigned char>(body.front());
        const std::size_t bytes = lead < 0x80 ? 1 : lead < 0xe0 ? 2 : lead < 0xf0 ? 3 : 4;
        if ((body.front() != '\\' && body.size() == bytes) ||
            (body.size() == 2 && body.front() == '\\' &&
             std::string_view("dDsSwW").find(body[1]) == std::string_view::npos) ||
            (body.front() == '\\' && body.size() == (body[1] == 'x' ? 4U :
                body[1] == 'u' ? 6U : body[1] == 'U' ? 10U : 0U))) return kUnbounded;
      }
      return 1;
    }
    if (c == '(') {
      const auto old_verbose = verbose_;
      bool unknown = false;
      if (pos_ < pattern_.size() && pattern_[pos_] == '?') {
        ++pos_;
        if (pos_ < pattern_.size() && pattern_[pos_] == '#') {
          while (pos_ < pattern_.size() && pattern_[pos_] != ')') ++pos_;
          if (pos_ < pattern_.size()) ++pos_;
          return 0;
        }
        if (pattern_.substr(pos_, 2) == "P<") {
          pos_ += 2;
          while (pos_ < pattern_.size() && pattern_[pos_] != '>') ++pos_;
          if (pos_ < pattern_.size()) ++pos_;
        } else if (pattern_.substr(pos_, 2) == "P=") {
          while (pos_ < pattern_.size() && pattern_[pos_] != ')') ++pos_;
          if (pos_ < pattern_.size()) ++pos_;
          return kUnbounded;
        } else if (pos_ < pattern_.size() && pattern_[pos_] == '(') {
          while (pos_ < pattern_.size() && pattern_[pos_] != ')') ++pos_;
          if (pos_ < pattern_.size()) ++pos_;
          (void)branch(true);
          return kUnbounded;  // GROUPREF_EXISTS
        } else if (pos_ < pattern_.size() && pattern_[pos_] == ':') ++pos_;
        else if (pos_ < pattern_.size() && std::string_view("=!<>").find(pattern_[pos_]) != std::string_view::npos) {
          unknown = true;
          if (pattern_[pos_] == '<') ++pos_;
          if (pos_ < pattern_.size()) ++pos_;
        } else {
          bool remove = false;
          while (pos_ < pattern_.size() && pattern_[pos_] != ':' && pattern_[pos_] != ')') {
            auto flag = pattern_[pos_++];
            if (flag == '-') remove = true;
            if (flag == 'x') verbose_ = !remove;
          }
          if (pos_ < pattern_.size() && pattern_[pos_] == ')') { ++pos_; return 0; }
          if (pos_ < pattern_.size()) ++pos_;
        }
      }
      auto width = branch(true);
      verbose_ = old_verbose;
      return unknown ? kUnbounded : width;
    }
    // Python counts Unicode code points, not UTF-8 bytes.
    while (pos_ < pattern_.size() && (static_cast<unsigned char>(pattern_[pos_]) & 0xc0) == 0x80) ++pos_;
    return 1;
  }
};

std::string python_pattern(std::string_view pattern) {
  std::string result;
  bool character_class = false;
  for (std::size_t i = 0; i < pattern.size(); ++i) {
    if (pattern[i] != '\\' || i + 1 == pattern.size()) {
      if (pattern[i] == '[') character_class = true;
      if (pattern[i] == ']') character_class = false;
      if (!character_class && pattern.substr(i, 2) == "{,") result += "{0";
      else result += pattern[i];
      continue;
    }
    const char escape = pattern[++i];
    if (escape == 'x') {
      const auto hex = [](char c) { return (c >= '0' && c <= '9') ||
          (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'); };
      if (i + 2 >= pattern.size() || !hex(pattern[i + 1]) || !hex(pattern[i + 2]))
        throw std::invalid_argument("incomplete hex escape in stop_regex");
    }
    if (escape >= '0' && escape <= '7' && i + 2 < pattern.size() &&
        pattern[i + 1] >= '0' && pattern[i + 1] <= '7' &&
        pattern[i + 2] >= '0' && pattern[i + 2] <= '7' && escape > '3')
      throw std::invalid_argument("octal escape outside range 0-0o377 in stop_regex");
    if (escape == 'u' || escape == 'U') {
      const auto size = escape == 'u' ? 4U : 8U;
      if (i + size >= pattern.size()) throw std::invalid_argument("incomplete Unicode escape in stop_regex");
      result += "\\x{" + std::string(pattern.substr(i + 1, size)) + "}";
      i += size;
    } else if (escape == 'N') {
      const auto end = pattern.find('}', i + 1);
      if (i + 1 == pattern.size() || pattern[i + 1] != '{' || end == pattern.npos)
        throw std::invalid_argument("malformed named Unicode escape in stop_regex");
      const auto name = std::string(pattern.substr(i + 2, end - i - 2));
      const auto code = unicode_name_character(name.c_str());
      if (code == UNINAME_INVALID) throw std::invalid_argument("unknown Unicode name in stop_regex: " + name);
      char digits[16];
      const auto converted = std::to_chars(digits, digits + sizeof(digits), code, 16);
      result += "\\x{" + std::string(digits, converted.ptr) + "}";
      i = end;
    } else if (escape == 's') {
      // Python's Unicode whitespace includes the four information separators;
      // PCRE2_UCP's whitespace class does not.
      const std::string whitespace = "\\x09-\\x0d\\x1c-\\x20\\x85\\p{Z}";
      result += character_class ? whitespace : "[" + whitespace + "]";
    } else if (escape == 'S') {
      if (character_class)
        throw std::invalid_argument("unsupported stop_regex: \\S inside a character class");
      result += "[^\\x09-\\x0d\\x1c-\\x20\\x85\\p{Z}]";
    } else if (escape == 'v') result += "\\x0b";  // Python: a literal vertical tab
    else if (escape == 'Z') result += "\\z";      // Python: strict end of string
    else {
      // Fail loudly for escapes whose PCRE meaning differs from Python, and
      // for named Unicode escapes requiring Python's Unicode-name database.
      if (((escape >= 'a' && escape <= 'z') || (escape >= 'A' && escape <= 'Z')) &&
          std::string_view("abfnrtxdswDSWAbB").find(escape) == std::string_view::npos)
        throw std::invalid_argument(std::string("unsupported stop_regex escape: \\") + escape);
      result += '\\'; result += escape;
    }
  }
  return result;
}

// Python's Unicode IGNORECASE includes dotted/dotless I, unlike PCRE2.
// Preserve group-local flag scopes and expand that equivalence class. Python
// Unicode mode is already the compile default; locale/ASCII modes reject by
// name rather than silently using different Unicode matching rules.
std::string python_flags_and_case(std::string_view pattern) {
  std::string result;
  bool caseless = false;
  std::vector<bool> stack;
  const auto literal = [&](std::size_t at) -> std::pair<std::string, std::size_t> {
    if (pattern[at] == '\\' && at + 1 < pattern.size()) {
      if (pattern[at + 1] == 'x') {
        const bool braces = at + 2 < pattern.size() && pattern[at + 2] == '{';
        const auto start = at + (braces ? 3 : 2);
        const auto end = braces ? pattern.find('}', start) : start + 2;
        if (end == pattern.npos || end > pattern.size()) return {"", 2};
        std::uint32_t code = 0;
        const auto parsed = std::from_chars(pattern.data() + start, pattern.data() + end, code, 16);
        if (parsed.ec == std::errc{} && parsed.ptr == pattern.data() + end) {
          if (code == 0x130 || code == 0x131) return {"i", end - at + (braces ? 1 : 0)};
          if (code < 128) return {std::string(1, static_cast<char>(code)), end - at + (braces ? 1 : 0)};
        }
      }
      return {"", 2};
    }
    if (pattern.substr(at, 2) == "İ" || pattern.substr(at, 2) == "ı") return {"i", 2};
    return {std::string(1, pattern[at]), 1};
  };
  for (std::size_t at = 0; at < pattern.size();) {
    if (pattern.substr(at, 3) == "(?#") {
      const auto end = pattern.find(')', at + 3);
      if (end == pattern.npos) throw std::invalid_argument("unterminated stop_regex comment");
      result += pattern.substr(at, end - at + 1); at = end + 1; continue;
    }
    if (pattern[at] == '(') {
      if (pattern.substr(at, 2) == "(*")
        throw std::invalid_argument("unsupported stop_regex group");
      if (pattern.substr(at, 2) == "(?") {
        const auto kind = at + 2 < pattern.size() ? pattern[at + 2] : '\0';
        if (std::string_view("imsxuLa-").find(kind) != std::string_view::npos) {
          auto end = pattern.find_first_of(":)", at + 2);
          if (end == pattern.npos) throw std::invalid_argument("unterminated stop_regex flags");
          std::string flags;
          bool remove = false, next = caseless;
          for (auto pos = at + 2; pos < end; ++pos) {
            const auto flag = pattern[pos];
            if (flag == 'a' || flag == 'L')
              throw std::invalid_argument("unsupported stop_regex flag: " + std::string(1, flag));
            if (std::string_view("imsxu-").find(flag) == std::string_view::npos)
              throw std::invalid_argument("invalid stop_regex flag");
            if (flag == '-') remove = true;
            if (flag == 'i') next = !remove;
            if (flag != 'u') flags += flag;
          }
          if (pattern[end] == ':') {
            stack.push_back(caseless);
            result += flags.empty() ? "(?:" : "(?" + flags + ":";
          } else if (!flags.empty()) result += "(?" + flags + ")";
          caseless = next; at = end + 1; continue;
        }
        if (pattern.substr(at, 4) == "(?P=") {
          const auto end = pattern.find(')', at + 4);
          if (end == pattern.npos) throw std::invalid_argument("unterminated stop_regex backreference");
          result += pattern.substr(at, end - at + 1); at = end + 1; continue;
        }
        if (pattern.substr(at, 4) == "(?P<") {
          const auto end = pattern.find('>', at + 4);
          if (end == pattern.npos) throw std::invalid_argument("unterminated stop_regex group name");
          stack.push_back(caseless);
          result += pattern.substr(at, end - at + 1); at = end + 1; continue;
        }
        if (std::string_view(":=!>(").find(kind) == std::string_view::npos &&
            pattern.substr(at, 4) != "(?<=" && pattern.substr(at, 4) != "(?<!")
          throw std::invalid_argument("unsupported stop_regex group");
      }
      stack.push_back(caseless); result += pattern[at++]; continue;
    }
    if (pattern[at] == ')') {
      if (!stack.empty()) { caseless = stack.back(); stack.pop_back(); }
      result += pattern[at++]; continue;
    }
    if (pattern[at] == '[') {
      auto end = at + 1;
      if (end < pattern.size() && pattern[end] == '^') ++end;
      if (end < pattern.size() && pattern[end] == ']') ++end;
      const auto start = end;
      bool turkish_i = false;
      while (end < pattern.size() && pattern[end] != ']') {
        auto [value, width] = literal(end);
        if (value == "i" || value == "I") turkish_i = true;
        if (value.size() == 1 && end + width < pattern.size() && pattern[end + width] == '-' &&
            end + width + 1 < pattern.size() && pattern[end + width + 1] != ']') {
          const auto [last, last_width] = literal(end + width + 1);
          if (last.size() == 1 && ((value[0] <= 'i' && last[0] >= 'i') ||
                                  (value[0] <= 'I' && last[0] >= 'I'))) turkish_i = true;
        }
        end += width;
      }
      if (pattern.substr(start, 2) == "[:")
        throw std::invalid_argument("unsupported stop_regex POSIX character class");
      result += pattern.substr(at, end - at);
      if (caseless && turkish_i) result += "iIİı";
      if (end < pattern.size()) result += pattern[end++];
      at = end; continue;
    }
    const auto [value, width] = literal(at);
    result += caseless && (value == "i" || value == "I") ? "[iIİı]" : std::string(pattern.substr(at, width));
    at += width;
  }
  return result;
}

// Python str.isalnum() plus underscore defines \w. PCRE2 10.43 added
// nonspacing marks and connector punctuation to its UCP \w (and \b/\B).
// Spell out Python's classes and boundaries instead of inheriting that change.
std::string python_word_classes(std::string_view pattern) {
  const std::string word = "[\\p{L}\\p{N}_]";
  const std::string nonword = "[^\\p{L}\\p{N}_]";
  std::string result;
  for (std::size_t at = 0; at < pattern.size();) {
    if (pattern.substr(at, 3) == "(?#") {
      const auto end = pattern.find(')', at + 3);
      result += pattern.substr(at, end - at + 1); at = end + 1; continue;
    }
    if (pattern[at] == '[') {
      ++at;
      const bool negated = at < pattern.size() && pattern[at] == '^';
      if (negated) ++at;
      std::string body;
      bool complement = false, last_dash = false;
      std::size_t tokens = 0;
      if (at < pattern.size() && pattern[at] == ']') {
        body += pattern[at++]; ++tokens;
      }
      while (at < pattern.size() && pattern[at] != ']') {
        if (pattern[at] == '\\' && at + 1 < pattern.size()) {
          const auto escape = pattern[at + 1];
          if (escape == 'w' || escape == 'W') {
            if ((last_dash && tokens > 1) ||
                (at + 3 < pattern.size() && pattern[at + 2] == '-' && pattern[at + 3] != ']'))
              throw std::invalid_argument("invalid stop_regex character range");
            if (escape == 'w') body += "\\p{L}\\p{N}_";
            else complement = true;
          } else body += pattern.substr(at, 2);
          at += 2; last_dash = false;
        } else {
          last_dash = pattern[at] == '-';
          body += pattern[at++];
        }
        ++tokens;
      }
      if (at == pattern.size()) throw std::invalid_argument("unterminated stop_regex character class");
      ++at;
      if (!complement) result += "[" + std::string(negated ? "^" : "") + body + "]";
      else {
        // A class is a union; keep \W's complement outside the bracket so
        // mixed and negated classes retain their meaning on older PCRE2 too.
        const auto alternatives = nonword + (body.empty() ? "" : "|[" + body + "]");
        result += negated ? "(?!(?:" + alternatives + "))[\\s\\S]"
                          : "(?:" + alternatives + ")";
      }
      continue;
    }
    if (pattern[at] == '\\' && at + 1 < pattern.size()) {
      const auto escape = pattern[at + 1];
      if (escape == 'w') result += word;
      else if (escape == 'W') result += nonword;
      else if (escape == 'b')
        result += "(?:(?<=" + word + ")(?!" + word + ")|(?<!" + word + ")(?=" + word + "))";
      else if (escape == 'B') {
        // Python's re never matches \B on empty input.
        result += "(?:(?=[\\s\\S])|(?<=[\\s\\S]))";
        result += "(?:(?<=" + word + ")(?=" + word + ")|(?<!" + word + ")(?!" + word + "))";
      } else result += pattern.substr(at, 2);
      at += 2;
    } else result += pattern[at++];
  }
  return result;
}
}  // namespace

struct StopRegex::Impl {
  pcre2_code* code = nullptr;
  std::int64_t length = 0;
  ~Impl() { pcre2_code_free(code); }
};

StopRegex::StopRegex(std::string_view pattern) {
  if (pattern.size() > 256)
    throw std::invalid_argument("stop_regex is " + std::to_string(pattern.size()) +
                                " bytes, over the 256-byte limit");
  auto impl = std::make_shared<Impl>();
  const auto translated = python_word_classes(python_flags_and_case(python_pattern(pattern)));
  int error;
  PCRE2_SIZE offset;
  const std::unique_ptr<pcre2_compile_context, decltype(&pcre2_compile_context_free)> context(
      pcre2_compile_context_create(nullptr), pcre2_compile_context_free);
  if (!context) throw std::bad_alloc();
  pcre2_set_newline(context.get(), PCRE2_NEWLINE_LF);
  impl->code = pcre2_compile(reinterpret_cast<PCRE2_SPTR>(translated.data()), translated.size(),
                             PCRE2_UTF | PCRE2_UCP, &error, &offset, context.get());
  if (!impl->code) {
    PCRE2_UCHAR message[256];
    pcre2_get_error_message(error, message, sizeof(message));
    throw std::invalid_argument("invalid stop_regex at position " + std::to_string(offset) +
                                ": " + reinterpret_cast<const char*>(message));
  }
  stop_regex_detail::CostParser(pattern).validate();
  impl->length = LengthParser(pattern).parse();
  impl_ = std::move(impl);
}

std::int64_t StopRegex::max_length() const noexcept { return impl_->length; }

std::optional<StopRegex::Match> StopRegex::search(std::string_view text) const {
  // Native BPE decode retains raw bytes; replace each incomplete/invalid UTF-8
  // subpart. A partial byte token must not turn an otherwise valid stop_regex
  // into a failed request.
  std::string decoded;
  if (u8_check(reinterpret_cast<const std::uint8_t*>(text.data()), text.size())) {
    decoded = http_json::utf8_lossy(text);
    text = decoded;
  }
  const std::unique_ptr<pcre2_match_data, decltype(&pcre2_match_data_free)> data(
      pcre2_match_data_create_from_pattern(impl_->code, nullptr), pcre2_match_data_free);
  if (!data) throw std::bad_alloc();
  const auto status = pcre2_match(impl_->code, reinterpret_cast<PCRE2_SPTR>(text.data()),
                                 text.size(), 0, 0, data.get(), nullptr);
  if (status == PCRE2_ERROR_NOMATCH) return std::nullopt;
  if (status < 0) throw std::invalid_argument("stop_regex match failed: " + std::to_string(status));
  auto offsets = pcre2_get_ovector_pointer(data.get());
  return Match{offsets[0], offsets[1] - offsets[0]};
}

std::int64_t stop_regex_max_len(const std::vector<std::string>& patterns) {
  if (patterns.size() > 32)
    throw std::invalid_argument("at most 32 stop_regex patterns are allowed, got " + std::to_string(patterns.size()));
  std::int64_t longest = 0;
  for (const auto& pattern : patterns) longest = std::max(longest, StopRegex(pattern).max_length());
  return longest;
}
}  // namespace qvac_grid
