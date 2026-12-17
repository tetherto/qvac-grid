#include "responses_adapters.h"

#include <array>
#include <cstdint>
#include <vector>

#include "qvac_grid/entrypoints/http_serving.h"
#include "qvac_grid/utils/json.h"
#include "qvac_grid/utils/python_json.h"

namespace qvac_grid::http::responses {
namespace {

// Python's str.encode("utf-8") of one code point (a lone surrogate has no
// UTF-8 form; the caller stops decoding before it).
void append_utf8(std::string &out, std::uint32_t code) {
  if (code < 0x80) {
    out.push_back(static_cast<char>(code));
  } else if (code < 0x800) {
    out.push_back(static_cast<char>(0xC0 | (code >> 6)));
    out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
  } else if (code < 0x10000) {
    out.push_back(static_cast<char>(0xE0 | (code >> 12)));
    out.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
  } else {
    out.push_back(static_cast<char>(0xF0 | (code >> 18)));
    out.push_back(static_cast<char>(0x80 | ((code >> 12) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
  }
}

std::optional<std::uint32_t> hex4(std::string_view text) {
  if (text.size() < 4) return std::nullopt;
  std::uint32_t value = 0;
  for (std::size_t i = 0; i < 4; ++i) {
    const char c = text[i];
    value <<= 4;
    if (c >= '0' && c <= '9') value |= static_cast<std::uint32_t>(c - '0');
    else if (c >= 'a' && c <= 'f') value |= static_cast<std::uint32_t>(c - 'a' + 10);
    else if (c >= 'A' && c <= 'F') value |= static_cast<std::uint32_t>(c - 'A' + 10);
    else return std::nullopt;
  }
  return value;
}

// The code point of the \uXXXX escape at i (a surrogate pair takes two
// escapes) and the index after it.
std::optional<std::pair<std::uint32_t, std::size_t>>
unicode_escape(std::string_view buffer, std::size_t i) {
  if (i + 6 > buffer.size()) return std::nullopt;
  const auto code = hex4(buffer.substr(i + 2, 4));
  if (!code) return std::nullopt;
  if (*code < 0xD800 || *code > 0xDBFF) {
    // A lone low surrogate decodes to a code point UTF-8 cannot carry.
    if (*code >= 0xDC00 && *code <= 0xDFFF) return std::nullopt;
    return std::pair{*code, i + 6};
  }
  if (i + 12 > buffer.size() || buffer.substr(i + 6, 2) != "\\u") return std::nullopt;
  const auto low = hex4(buffer.substr(i + 8, 4));
  if (!low || *low < 0xDC00 || *low > 0xDFFF) return std::nullopt;
  return std::pair{0x10000 + ((*code - 0xD800) << 10) + (*low - 0xDC00), i + 12};
}

// The index just past the opening quote of the "input" value.
std::optional<std::size_t> payload_start(std::string_view buffer) {
  const std::string key = "\"" + std::string(kCustomToolInputKey) + "\"";
  const auto key_at = buffer.find(key);
  if (key_at == std::string_view::npos) return std::nullopt;
  const auto colon = buffer.find(':', key_at + key.size());
  if (colon == std::string_view::npos) return std::nullopt;
  const auto quote = buffer.find('"', colon + 1);
  if (quote == std::string_view::npos) return std::nullopt;
  return quote + 1;
}

bool valid_utf8(std::string_view text) {
  std::size_t i = 0;
  while (i < text.size()) {
    const auto c = static_cast<unsigned char>(text[i]);
    std::size_t length = 0;
    std::uint32_t code = 0;
    if (c < 0x80) { ++i; continue; }
    if ((c & 0xE0) == 0xC0) { length = 2; code = c & 0x1F; }
    else if ((c & 0xF0) == 0xE0) { length = 3; code = c & 0x0F; }
    else if ((c & 0xF8) == 0xF0) { length = 4; code = c & 0x07; }
    else return false;
    if (i + length > text.size()) return false;
    for (std::size_t k = 1; k < length; ++k) {
      const auto next = static_cast<unsigned char>(text[i + k]);
      if ((next & 0xC0) != 0x80) return false;
      code = (code << 6) | (next & 0x3F);
    }
    if ((length == 2 && code < 0x80) || (length == 3 && code < 0x800) ||
        (length == 4 && (code < 0x10000 || code > 0x10FFFF)) ||
        (code >= 0xD800 && code <= 0xDFFF))
      return false;
    i += length;
  }
  return true;
}

std::uint32_t adler32(std::string_view data) {
  std::uint32_t a = 1, b = 0;
  for (const char c : data) {
    a = (a + static_cast<unsigned char>(c)) % 65521;
    b = (b + a) % 65521;
  }
  return (b << 16) | a;
}

constexpr std::string_view kBase64Url =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";

std::string base64url_encode(std::string_view data) {
  std::string out;
  out.reserve((data.size() + 2) / 3 * 4);
  std::size_t i = 0;
  for (; i + 3 <= data.size(); i += 3) {
    const std::uint32_t v = (static_cast<unsigned char>(data[i]) << 16) |
                            (static_cast<unsigned char>(data[i + 1]) << 8) |
                            static_cast<unsigned char>(data[i + 2]);
    out.push_back(kBase64Url[(v >> 18) & 63]);
    out.push_back(kBase64Url[(v >> 12) & 63]);
    out.push_back(kBase64Url[(v >> 6) & 63]);
    out.push_back(kBase64Url[v & 63]);
  }
  if (const std::size_t rest = data.size() - i; rest != 0) {
    std::uint32_t v = static_cast<unsigned char>(data[i]) << 16;
    if (rest == 2) v |= static_cast<unsigned char>(data[i + 1]) << 8;
    out.push_back(kBase64Url[(v >> 18) & 63]);
    out.push_back(kBase64Url[(v >> 12) & 63]);
    out.push_back(rest == 2 ? kBase64Url[(v >> 6) & 63] : '=');
    out.push_back('=');
  }
  return out;
}

// base64.urlsafe_b64decode (binascii.a2b_base64, non-strict): characters
// outside the alphabet are skipped; incorrect padding is an error.
std::optional<std::string> base64url_decode(std::string_view text) {
  std::string out;
  std::uint32_t buffer = 0;
  int bits = 0;
  std::size_t quantum = 0;  // significant characters in the current group
  std::size_t padding = 0;
  for (const char c : text) {
    if (c == '=') {
      // Padding is accepted once at least two characters began the group.
      if (quantum >= 2) {
        ++padding;
        if (quantum + padding >= 4) {
          quantum = 0;
          padding = 0;
          buffer = 0;
          bits = 0;
          // binascii stops at a complete padded group.
          return out;
        }
      }
      continue;
    }
    const auto position = kBase64Url.find(c);
    if (position == std::string_view::npos) continue;
    padding = 0;
    buffer = (buffer << 6) | static_cast<std::uint32_t>(position);
    bits += 6;
    quantum = (quantum + 1) % 4;
    if (bits >= 8) {
      bits -= 8;
      out.push_back(static_cast<char>((buffer >> bits) & 0xFF));
    }
  }
  if (quantum != 0) return std::nullopt;  // "Incorrect padding"
  return out;
}

// RFC 1951 inflate (stored, fixed and dynamic Huffman blocks).
class Inflater {
 public:
  explicit Inflater(std::string_view input) : input_(input) {}

  bool run(std::string &out) {
    bool last = false;
    while (!last) {
      const auto final = bits(1);
      const auto type = bits(2);
      if (!final || !type) return false;
      last = *final == 1;
      bool ok = false;
      if (*type == 0) ok = stored(out);
      else if (*type == 1) ok = fixed(out);
      else if (*type == 2) ok = dynamic(out);
      if (!ok) return false;
    }
    return true;
  }
  // The byte offset after the deflate stream (the adler32 trailer follows).
  [[nodiscard]] std::size_t consumed() const noexcept { return position_; }

 private:
  struct Huffman {
    std::array<std::uint16_t, 16> count{};
    std::vector<std::uint16_t> symbol;
  };

  std::optional<std::uint32_t> bits(int need) {
    std::uint64_t value = bit_buffer_;
    while (bit_count_ < need) {
      if (position_ >= input_.size()) return std::nullopt;
      value |= static_cast<std::uint64_t>(static_cast<unsigned char>(input_[position_++]))
               << bit_count_;
      bit_count_ += 8;
    }
    bit_buffer_ = static_cast<std::uint32_t>(value >> need);
    bit_count_ -= need;
    return static_cast<std::uint32_t>(value & ((1ULL << need) - 1));
  }

  bool stored(std::string &out) {
    bit_buffer_ = 0;
    bit_count_ = 0;
    if (position_ + 4 > input_.size()) return false;
    const auto byte = [&](std::size_t i) {
      return static_cast<std::uint32_t>(static_cast<unsigned char>(input_[position_ + i]));
    };
    const std::uint32_t length = byte(0) | (byte(1) << 8);
    const std::uint32_t inverse = byte(2) | (byte(3) << 8);
    if (length != (~inverse & 0xFFFF)) return false;
    position_ += 4;
    if (position_ + length > input_.size()) return false;
    out.append(input_.substr(position_, length));
    position_ += length;
    return true;
  }

  static bool build(Huffman &h, const std::uint16_t *lengths, std::size_t n) {
    h.count.fill(0);
    for (std::size_t i = 0; i < n; ++i) ++h.count[lengths[i]];
    if (h.count[0] == n) return true;  // no codes: complete for decoding nothing
    int left = 1;
    for (int len = 1; len < 16; ++len) {
      left <<= 1;
      left -= h.count[len];
      if (left < 0) return false;  // over-subscribed
    }
    std::array<std::uint16_t, 16> offsets{};
    for (int len = 1; len < 15; ++len) offsets[len + 1] = offsets[len] + h.count[len];
    h.symbol.assign(n, 0);
    for (std::size_t i = 0; i < n; ++i)
      if (lengths[i] != 0) h.symbol[offsets[lengths[i]]++] = static_cast<std::uint16_t>(i);
    return true;
  }

  std::optional<int> decode(const Huffman &h) {
    int code = 0, first = 0, index = 0;
    for (int len = 1; len < 16; ++len) {
      const auto bit = bits(1);
      if (!bit) return std::nullopt;
      code |= static_cast<int>(*bit);
      const int count = h.count[len];
      if (code - count < first) return h.symbol[index + (code - first)];
      index += count;
      first += count;
      first <<= 1;
      code <<= 1;
    }
    return std::nullopt;
  }

  bool codes(std::string &out, const Huffman &lencode, const Huffman &distcode) {
    static constexpr std::uint16_t kLengthBase[29] = {
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
        35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
    static constexpr std::uint16_t kLengthExtra[29] = {
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
        3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
    static constexpr std::uint16_t kDistBase[30] = {
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129,
        193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097,
        6145, 8193, 12289, 16385, 24577};
    static constexpr std::uint16_t kDistExtra[30] = {
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6,
        6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};
    while (true) {
      const auto symbol = decode(lencode);
      if (!symbol) return false;
      if (*symbol < 256) {
        out.push_back(static_cast<char>(*symbol));
      } else if (*symbol == 256) {
        return true;
      } else {
        const int index = *symbol - 257;
        if (index >= 29) return false;
        const auto extra = bits(kLengthExtra[index]);
        if (!extra) return false;
        const std::size_t length = kLengthBase[index] + *extra;
        const auto dist_symbol = decode(distcode);
        if (!dist_symbol || *dist_symbol >= 30) return false;
        const auto dist_extra = bits(kDistExtra[*dist_symbol]);
        if (!dist_extra) return false;
        const std::size_t distance = kDistBase[*dist_symbol] + *dist_extra;
        if (distance > out.size()) return false;
        for (std::size_t i = 0; i < length; ++i) out.push_back(out[out.size() - distance]);
      }
    }
  }

  bool fixed(std::string &out) {
    std::uint16_t lengths[288 + 30];
    std::size_t i = 0;
    for (; i < 144; ++i) lengths[i] = 8;
    for (; i < 256; ++i) lengths[i] = 9;
    for (; i < 280; ++i) lengths[i] = 7;
    for (; i < 288; ++i) lengths[i] = 8;
    Huffman lencode, distcode;
    build(lencode, lengths, 288);
    for (i = 0; i < 30; ++i) lengths[i] = 5;
    build(distcode, lengths, 30);
    return codes(out, lencode, distcode);
  }

  bool dynamic(std::string &out) {
    static constexpr std::uint8_t kOrder[19] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5,
                                                11, 4, 12, 3, 13, 2, 14, 1, 15};
    const auto nlen_bits = bits(5), ndist_bits = bits(5), ncode_bits = bits(4);
    if (!nlen_bits || !ndist_bits || !ncode_bits) return false;
    const std::size_t nlen = *nlen_bits + 257, ndist = *ndist_bits + 1,
                      ncode = *ncode_bits + 4;
    if (nlen > 286 || ndist > 30) return false;
    std::uint16_t lengths[320] = {};
    for (std::size_t i = 0; i < ncode; ++i) {
      const auto value = bits(3);
      if (!value) return false;
      lengths[kOrder[i]] = static_cast<std::uint16_t>(*value);
    }
    Huffman lencode, distcode;
    if (!build(lencode, lengths, 19)) return false;
    std::size_t index = 0;
    while (index < nlen + ndist) {
      const auto symbol = decode(lencode);
      if (!symbol) return false;
      if (*symbol < 16) {
        lengths[index++] = static_cast<std::uint16_t>(*symbol);
        continue;
      }
      std::uint16_t length = 0;
      std::optional<std::uint32_t> repeat;
      if (*symbol == 16) {
        if (index == 0) return false;
        length = lengths[index - 1];
        repeat = bits(2);
        if (repeat) *repeat += 3;
      } else if (*symbol == 17) {
        repeat = bits(3);
        if (repeat) *repeat += 3;
      } else {
        repeat = bits(7);
        if (repeat) *repeat += 11;
      }
      if (!repeat || index + *repeat > nlen + ndist) return false;
      for (std::uint32_t k = 0; k < *repeat; ++k) lengths[index++] = length;
    }
    if (lengths[256] == 0) return false;
    if (!build(lencode, lengths, nlen)) return false;
    if (!build(distcode, lengths + nlen, ndist)) return false;
    return codes(out, lencode, distcode);
  }

  std::string_view input_;
  std::size_t position_ = 0;
  std::uint32_t bit_buffer_ = 0;
  int bit_count_ = 0;
};

}  // namespace

std::string python_json_dumps(const Ordered &value) {
  return qvac_grid::detail::PythonJsonRoundTrip::normalize(
      value.dump(-1, ' ', false, Ordered::error_handler_t::replace));
}

Ordered custom_tool_parameters() {
  Ordered input = Ordered::object();
  input["type"] = "string";
  input["description"] = "The freeform text payload for this tool.";
  Ordered properties = Ordered::object();
  properties[std::string(kCustomToolInputKey)] = std::move(input);
  Ordered schema = Ordered::object();
  schema["type"] = "object";
  schema["properties"] = std::move(properties);
  schema["required"] = Ordered::array({std::string(kCustomToolInputKey)});
  schema["additionalProperties"] = false;
  return schema;
}

std::optional<std::string> custom_tool_description(const Ordered &description,
                                                   const Ordered &tool_format) {
  std::vector<std::string> parts;
  if (description.is_string() && !description.get_ref<const std::string &>().empty())
    parts.push_back(description.get<std::string>());
  if (tool_format.is_object() && tool_format.value("type", Ordered()) == "grammar") {
    const auto text = [&](const char *key, std::string fallback) {
      const auto found = tool_format.find(key);
      // `x or default`: any falsy value (missing, null, "") takes the default.
      if (found == tool_format.end() || !found->is_string() ||
          found->get_ref<const std::string &>().empty())
        return fallback;
      return found->get<std::string>();
    };
    parts.push_back("The payload must conform to this " + text("syntax", "lark") +
                    " grammar:\n" + text("definition", ""));
  }
  if (parts.empty()) return std::nullopt;
  std::string joined;
  for (std::size_t i = 0; i < parts.size(); ++i) joined += (i ? "\n\n" : "") + parts[i];
  if (joined.empty()) return std::nullopt;
  return joined;
}

std::string encode_custom_tool_input(std::string_view payload) {
  return "{" + qvac_grid::detail::quote_json(kCustomToolInputKey) + ": " +
         qvac_grid::detail::quote_json(payload) + "}";
}

std::string decode_custom_tool_input(std::string_view arguments) {
  Ordered parsed;
  try {
    parsed = Ordered::parse(arguments);
  } catch (const Ordered::exception &) {
    return std::string(arguments);
  }
  if (parsed.is_object()) {
    if (const auto found = parsed.find(std::string(kCustomToolInputKey));
        found != parsed.end() && found->is_string())
      return found->get<std::string>();
    if (parsed.size() == 1 && parsed.begin()->is_string())
      return parsed.begin()->get<std::string>();
  }
  return std::string(arguments);
}

std::string decode_custom_tool_input_prefix(std::string_view buffer) {
  const auto start = payload_start(buffer);
  if (!start) return {};
  std::string out;
  std::size_t i = *start;
  while (i < buffer.size()) {
    const char ch = buffer[i];
    if (ch == '"') break;
    if (ch != '\\') {
      out.push_back(ch);
      ++i;
      continue;
    }
    if (i + 1 >= buffer.size()) break;
    const char escape = buffer[i + 1];
    char simple = 0;
    switch (escape) {
      case '"': simple = '"'; break;
      case '\\': simple = '\\'; break;
      case '/': simple = '/'; break;
      case 'b': simple = '\b'; break;
      case 'f': simple = '\f'; break;
      case 'n': simple = '\n'; break;
      case 'r': simple = '\r'; break;
      case 't': simple = '\t'; break;
      default: break;
    }
    if (simple != 0) {
      out.push_back(simple);
      i += 2;
      continue;
    }
    if (escape == 'u') {
      const auto decoded = unicode_escape(buffer, i);
      if (!decoded) break;
      append_utf8(out, decoded->first);
      i = decoded->second;
      continue;
    }
    break;
  }
  return out;
}

Ordered label_developer_content(const Ordered &content) {
  const std::string label(kDeveloperBlockLabel);
  if (content.is_string()) return label + "\n" + content.get<std::string>();
  if (content.is_array()) {
    Ordered labelled = content;
    for (auto &part : labelled) {
      if (part.is_object()) {
        const auto text = part.find("text");
        if (text != part.end() && text->is_string()) {
          *text = label + "\n" + text->get<std::string>();
          return labelled;
        }
      }
    }
    Ordered first = Ordered::object();
    first["type"] = "input_text";
    first["text"] = label;
    labelled.insert(labelled.begin(), std::move(first));
    return labelled;
  }
  return content;
}

std::string zlib_store(std::string_view data) {
  std::string out;
  out.push_back(static_cast<char>(0x78));
  out.push_back(static_cast<char>(0x01));
  std::size_t offset = 0;
  do {
    const std::size_t length = std::min<std::size_t>(65535, data.size() - offset);
    const bool final = offset + length == data.size();
    out.push_back(static_cast<char>(final ? 1 : 0));
    out.push_back(static_cast<char>(length & 0xFF));
    out.push_back(static_cast<char>((length >> 8) & 0xFF));
    out.push_back(static_cast<char>(~length & 0xFF));
    out.push_back(static_cast<char>((~length >> 8) & 0xFF));
    out.append(data.substr(offset, length));
    offset += length;
  } while (offset < data.size());
  const std::uint32_t check = adler32(data);
  for (int shift = 24; shift >= 0; shift -= 8)
    out.push_back(static_cast<char>((check >> shift) & 0xFF));
  return out;
}

std::optional<std::string> zlib_inflate(std::string_view stream) {
  if (stream.size() < 6) return std::nullopt;
  const auto cmf = static_cast<unsigned char>(stream[0]);
  const auto flg = static_cast<unsigned char>(stream[1]);
  if ((cmf & 0x0F) != 8 || (cmf >> 4) > 7 || ((cmf << 8) | flg) % 31 != 0 || (flg & 0x20))
    return std::nullopt;
  Inflater inflater(stream.substr(2));
  std::string out;
  if (!inflater.run(out)) return std::nullopt;
  const std::size_t trailer = 2 + inflater.consumed();
  if (trailer + 4 > stream.size()) return std::nullopt;
  std::uint32_t check = 0;
  for (std::size_t i = 0; i < 4; ++i)
    check = (check << 8) | static_cast<unsigned char>(stream[trailer + i]);
  if (check != adler32(out)) return std::nullopt;
  return out;
}

std::string encode_reasoning_state(std::string_view text) {
  return std::string(kReasoningStatePrefix) + base64url_encode(zlib_store(text));
}

std::optional<std::string> decode_reasoning_state(const Ordered &blob) {
  if (!blob.is_string()) return std::nullopt;
  const auto &text = blob.get_ref<const std::string &>();
  if (!text.starts_with(kReasoningStatePrefix)) return std::nullopt;
  const auto raw = base64url_decode(std::string_view(text).substr(kReasoningStatePrefix.size()));
  if (!raw) return std::nullopt;
  auto inflated = zlib_inflate(*raw);
  if (!inflated || !valid_utf8(*inflated)) return std::nullopt;
  return inflated;
}

}  // namespace qvac_grid::http::responses
