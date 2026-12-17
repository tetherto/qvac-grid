#include "qvac_grid/multimodal/multimodal.h"
#include <iostream>

using namespace qvac_grid;
namespace {
std::string hex(std::span<const std::byte> value) {
  constexpr char chars[]="0123456789abcdef";std::string out;
  for(auto b:value) {const auto c=std::to_integer<unsigned>(b);out+=chars[c>>4];out+=chars[c&15];}
  return out;
}
MultimodalTensor tensor(const json::Value& v) {
  MultimodalTensor t;t.dtype=v.at("dtype").string();
  for(const auto& d:v.at("shape").array()) t.shape.push_back(d.integer());
  for(const auto& b:v.at("data").array()) t.data.push_back(std::byte(b.integer()));
  t.validate();return t;
}
}
int main() {
  try {
    for(std::string line;std::getline(std::cin,line);) {
      const auto v=json::parse(line);MultimodalDataItem item;
      item.feature=tensor(v.at("feature"));
      for(const auto& [key,value]:v.at("metadata").object()) item.model_specific_data.emplace(key,tensor(value));
      if(!v.at("fingerprint").is_null()) item.bind_processor_fingerprint(v.at("fingerprint").string());
      std::optional<std::uint64_t> hint;
      if(!v.at("hint").is_null()) hint=std::stoull(v.at("hint").string());
      item.resolve_input_identity(hint);
      const auto initial=item;
      if(!v.at("rebind").is_null()) item.bind_processor_fingerprint(v.at("rebind").string());
      // Prompt/routing ownership is deliberately outside the encoder key.
      item.offsets={{0,0}};
      MultimodalProcessorOutput mm{{item},{1},{},1,2,3,{},0};
      mm.padded_input_ids=pad_mm_tokens(mm.input_ids,mm.mm_items);
      const auto copy=deserialize_multimodal(serialize_multimodal(mm));
      if(copy!=mm) throw std::runtime_error("typed identity/processor scope lost in transport");
      std::cout<<"{\"identity\":"<<json::quote_string(hex(*item.identity))<<",\"hash\":"
          <<item.hash<<",\"pads\":[";
      for(std::size_t i=0;i<4;++i) std::cout<<(i?",":"")<<item.pad_values[i];
      std::cout<<"],\"namespace\":"<<json::quote_string(multimodal_cache_namespace(mm.mm_items))<<"}\n";
    }
    return 0;
  } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
