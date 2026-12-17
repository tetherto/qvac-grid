#include "qvac_grid/multimodal/multimodal.h"
#include "qvac_grid/model_loader/kernel_manifest.h"
#include "qvac_grid/common/sha256.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace qvac_grid {
namespace {
std::vector<std::byte> unhex(std::string_view value) {
  std::vector<std::byte> result;
  auto nibble = [](char c) -> unsigned {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    throw std::invalid_argument("content_hash contains non-hexadecimal characters");
  };
  for (std::size_t i = 0; i < value.size(); i += 2)
    result.push_back(std::byte((nibble(value[i]) << 4) | nibble(value[i+1])));
  return result;
}
std::string bytes_string(std::span<const std::byte> value) {
  return {reinterpret_cast<const char*>(value.data()), value.size()};
}
std::uint64_t read_big(std::span<const std::byte> value) {
  std::uint64_t result = 0;
  for (auto byte : value) result = (result << 8) | std::to_integer<unsigned>(byte);
  return result;
}
std::string big_bytes(std::uint64_t value, std::size_t length = 8) {
  std::string result(length, '\0');
  for (std::size_t i = 0; i < length; ++i) {
    result[length-i-1] = static_cast<char>(value & 255);
    value >>= 8;
  }
  return result;
}
std::array<std::int64_t,4> pad_values(std::string_view identity) {
  const auto digest = unhex(sha256_hex(std::string("sglang-mm-wide-pad-v1") + std::string(identity)));
  std::array<std::int64_t,4> result;
  for (std::size_t i = 0; i < result.size(); ++i)
    result[i] = 1000000 + (read_big(std::span(digest).subspan(i*8,8)) & ((1ULL<<62)-1));
  return result;
}
std::string canonical(const json::Value& v) {
  using json::quote_string;
  if (v.is_null()) return "{\"type\":\"none\"}";
  if (v.is_boolean()) return std::string("{\"type\":\"bool\",\"value\":") + (v.boolean()?"true}":"false}");
  if (v.is_integer_literal()) return "{\"type\":\"int\",\"value\":"+quote_string(v.integer_literal())+"}";
  if (v.is_number()) {
    const auto bits = big_bytes(std::bit_cast<std::uint64_t>(v.number()));
    constexpr char hex[] = "0123456789abcdef";
    std::string encoded;
    for (unsigned char c : bits) { encoded += hex[c>>4]; encoded += hex[c&15]; }
    return "{\"bits\":\""+encoded+"\",\"type\":\"float64\"}";
  }
  if (v.is_string()) {
    // Python json.dumps defaults to ensure_ascii=True, including surrogate
    // pairs. JSON identity must therefore escape non-ASCII UTF-8 exactly.
    std::string escaped = "\"";
    const auto quoted = quote_string(v.string());
    constexpr char hex[] = "0123456789abcdef";
    auto emit = [&](std::uint32_t c) {
      escaped += "\\u";
      for (int shift : {12,8,4,0}) escaped += hex[(c>>shift)&15];
    };
    for (std::size_t i=1; i+1<quoted.size();) {
      auto c = static_cast<unsigned char>(quoted[i++]);
      if (c<128) { escaped += static_cast<char>(c); continue; }
      int n = c<224?1:c<240?2:3;
      std::uint32_t code = c & (n==1?31:n==2?15:7);
      while(n--) { if(i+1>=quoted.size()) throw std::invalid_argument("invalid UTF-8 identity"); code=(code<<6)|(quoted[i++]&63); }
      if(code>65535) { code-=65536; emit(0xd800+(code>>10)); emit(0xdc00+(code&1023)); }
      else emit(code);
    }
    escaped += '"';
    return "{\"type\":\"str\",\"value\":"+escaped+"}";
  }
  std::string items;
  if (v.is_array()) {
    for (const auto& child : v.array()) { if(!items.empty()) items+=','; items+=canonical(child); }
    return "{\"items\":["+items+"],\"type\":\"list\"}";
  }
  std::vector<std::pair<std::string,std::string>> pairs;
  for (const auto& [key,value] : v.object()) pairs.emplace_back(canonical(json::Value(key)),canonical(value));
  std::sort(pairs.begin(),pairs.end());
  for (const auto& [key,value] : pairs) { if(!items.empty()) items+=','; items+='['+key+','+value+']'; }
  return "{\"items\":["+items+"],\"type\":\"mapping\"}";
}
} // namespace

std::string parse_mm_content_hash(std::string_view value) {
  if(!value.starts_with("sha256:")) throw std::invalid_argument("content_hash must use the form 'sha256:<64 hex digits>'");
  if(value.size()!=71) throw std::invalid_argument("content_hash must contain exactly 64 SHA-256 hex digits");
  (void)unhex(value.substr(7));
  std::string result(value);
  std::transform(result.begin()+7,result.end(),result.begin()+7,[](unsigned char c){return std::tolower(c);});
  return result;
}
std::string mm_content_digest(std::string_view bytes) { return "sha256:"+sha256_hex(bytes); }
std::string canonical_mm_json(const json::Value& value) { return canonical(value); }
std::string build_mm_artifact_key(std::string_view digest, std::string_view modality,
    std::string_view fingerprint,const json::Value& kwargs) {
  return mm_content_digest(canonical(json::Value(json::Value::Object{
    {"content_digest",json::Value(parse_mm_content_hash(digest))},
    {"modality",json::Value(std::string(modality))},
    {"processor_fingerprint",json::Value(std::string(fingerprint))},
    {"preprocess_kwargs",kwargs}})));
}
void MultimodalDataItem::set_hash(std::uint64_t value) {
  hash=value; identity.reset(); pad_values=qvac_grid::pad_values(big_bytes(hash));
}
void MultimodalDataItem::set_pad_value() {
  if (!has_pad_values()) resolve_input_identity();
}
void MultimodalDataItem::set_identity(std::span<const std::byte> value) {
  if(value.size()!=32) throw std::invalid_argument("multimodal identity must be 32 bytes");
  identity.emplace(); std::copy(value.begin(),value.end(),identity->begin());
  hash=read_big(value.first(8)); pad_values=qvac_grid::pad_values(bytes_string(value));
}
std::vector<std::int64_t> pad_mm_tokens(std::span<const std::int64_t> ids,std::span<const MultimodalDataItem> items) {
  std::vector<std::int64_t> result(ids.begin(),ids.end());
  for(const auto& item : items) for(auto [start,end] : item.offsets) {
    if(start<0 || end<start) throw std::invalid_argument("invalid multimodal offset");
    const auto stop=std::min<std::int64_t>(end,static_cast<std::int64_t>(ids.size())-1);
    if (item.has_pad_values())
      for(auto i=start;i<=stop;++i) result[i]=item.pad_values[(i-start)%4];
  }
  return result;
}
void MultimodalTensor::validate() const {
  static const std::map<std::string,std::size_t> widths{{"float64",8},{"float32",4},{"float16",2},{"bfloat16",2},{"int64",8},{"uint8",1},{"int32",4}};
  const auto it=widths.find(dtype);
  if(it==widths.end()) throw std::invalid_argument("unsupported CPU multimodal tensor dtype: "+dtype);
  std::size_t size=it->second;
  for(auto dim:shape) {
    if(dim<0 || (dim && size>std::numeric_limits<std::size_t>::max()/dim)) throw std::invalid_argument("invalid multimodal tensor shape");
    size*=dim;
  }
  if(size!=data.size()) throw std::invalid_argument("multimodal tensor byte count does not match shape");
}
void MultimodalProcessorOutput::finalize() {
  validate();
  for (auto& item:mm_items) item.set_pad_value();
  padded_input_ids=pad_mm_tokens(input_ids,mm_items);
  validate();
}
void MultimodalProcessorOutput::validate() const {
  if(input_ids.size()!=padded_input_ids.size() ||
     (!mrope_positions.empty() && mrope_positions.size()!=3*input_ids.size()))
    throw std::invalid_argument("multimodal token/position lengths disagree");
  for(auto id:input_ids) if(id<0 || id>=1000000) throw std::invalid_argument("multimodal input ID overlaps padding namespace");
  for(const auto& item:mm_items) {
    if(item.modality!="image" && item.modality!="video") throw std::invalid_argument("unsupported multimodal modality: "+item.modality);
    item.feature.validate();
    for(const auto& [key,tensor]:item.model_specific_data) tensor.validate();
    for(auto [start,end]:item.offsets) if(start<0 || end<start || end>=static_cast<std::int64_t>(input_ids.size()))
      throw std::invalid_argument("multimodal offsets outside prompt");
    if (!item.has_pad_values()) {
      if (item.identity || item.hash || item.pad_values!=std::array<std::int64_t,4>{})
        throw std::invalid_argument("unresolved multimodal feature has a partial identity");
      continue;
    }
    MultimodalDataItem expected;
    if(item.identity) expected.set_identity(*item.identity); else expected.set_hash(item.hash);
    if(expected.hash!=item.hash || expected.pad_values!=item.pad_values) throw std::invalid_argument("multimodal identity/sentinels disagree");
  }
  if(padded_input_ids!=pad_mm_tokens(input_ids,mm_items)) throw std::invalid_argument("multimodal padded IDs disagree");
}
} // namespace qvac_grid
