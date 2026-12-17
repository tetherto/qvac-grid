#include "qvac_grid/multimodal/multimodal.h"
#include "qvac_grid/model_loader/kernel_manifest.h"
#include <blake3.h>
#include <algorithm>
#include <cctype>
#include <cstring>

namespace qvac_grid {
namespace {
// All transported tensors are dense CPU torch tensors; device and physical
// storage handles are not semantic.
std::string big(std::uint64_t n) {
  std::string s(8, '\0');
  for (int i=7; i>=0; --i) { s[i]=static_cast<char>(n&255); n>>=8; }
  return s;
}
std::string frame(std::string_view tag,const std::vector<std::string>& parts) {
  std::string s(tag);
  for (const auto& p:parts) { s+=big(p.size());s+=p; }
  return s;
}
std::string digest(std::string_view bytes) {
  blake3_hasher h;blake3_hasher_init(&h);
  blake3_hasher_update(&h,bytes.data(),bytes.size());
  std::string result(BLAKE3_OUT_LEN,'\0');
  blake3_hasher_finalize(&h,reinterpret_cast<std::uint8_t*>(result.data()),result.size());
  return result;
}
std::string structured(std::string_view encoded) {
  return digest(std::string("sglang-mm-structured-identity-v1")+std::string(encoded));
}
std::string str(std::string_view value) { return frame("str",{std::string(value)}); }
std::string bytes(std::string_view value) { return frame("bytes",{digest(value)}); }
std::string tensor(const MultimodalTensor& t) {
  if(t.dtype.empty()) return "none";
  t.validate();
  std::vector<std::string> shape;
  for(auto n:t.shape) shape.push_back(frame("int",{std::to_string(n)}));
  return frame("tensor",{"torch."+t.dtype,frame("tuple",shape),
      digest({reinterpret_cast<const char*>(t.data.data()),t.data.size()})});
}
std::string metadata(const std::map<std::string,MultimodalTensor>& values) {
  std::vector<std::pair<std::string,std::string>> pairs;
  for(const auto& [key,value]:values) pairs.emplace_back(str(key),tensor(value));
  std::sort(pairs.begin(),pairs.end());
  std::vector<std::string> fields;
  for(const auto& [key,value]:pairs) fields.push_back(frame("pair",{key,value}));
  return frame("dict",fields);
}
void adopt(MultimodalDataItem& item,const std::string& value) {
  item.set_identity({reinterpret_cast<const std::byte*>(value.data()),value.size()});
}
}
void MultimodalDataItem::resolve_input_identity(std::optional<std::uint64_t> hint) {
  std::string name=modality;
  std::transform(name.begin(),name.end(),name.begin(),[](unsigned char c){return std::toupper(c);});
  if(processor_fingerprint) (void)parse_mm_content_hash(*processor_fingerprint);
  adopt(*this,structured(frame("tuple",{str("multimodal-item-v2"),str(name),str("NORMAL"),
      processor_fingerprint?str(*processor_fingerprint):"none",
      hint?frame("int",{std::to_string(*hint)}):"none",tensor(feature),"none",metadata(model_specific_data)})));
}
bool MultimodalDataItem::bind_processor_fingerprint(std::string_view value) {
  if(processor_fingerprint) {
    if(*processor_fingerprint!=value) throw std::invalid_argument("Multimodal item belongs to a different processor");
    return false;
  }
  (void)parse_mm_content_hash(value);
  processor_fingerprint=std::string(value);
  if(identity) {
    const std::string old(reinterpret_cast<const char*>(identity->data()),identity->size());
    adopt(*this,structured(frame("tuple",{str("processor"),str(value),bytes(old)})));
  }
  return true;
}
std::array<std::byte,32> resolve_mm_item_identity(std::optional<std::uint64_t> existing_hash,
    std::optional<std::string_view> artifact_key) {
  const auto value=structured(frame("tuple",{str("multimodal-item-v2"),str(""),str(""),
      artifact_key?str(parse_mm_content_hash(*artifact_key)):"none",
      existing_hash?frame("int",{std::to_string(*existing_hash)}):"none","none","none","none"}));
  std::array<std::byte,32> result;
  std::memcpy(result.data(),value.data(),result.size());
  return result;
}
void MultimodalDataItem::resolve_artifact_identity(
    std::span<const MultimodalTensor> inputs,std::string_view source_namespace) {
  (void)parse_mm_content_hash(source_namespace);
  std::vector<std::string> values;
  for(const auto& input:inputs) values.push_back(tensor(input));
  adopt(*this,structured(frame("tuple",{str("multimodal-item-v2"),str(""),str(""),
      str(source_namespace),"none",frame("tuple",values),"none","none"})));
}
std::string MultimodalDataItem::cache_key() const {
  if(identity) return "identity:"+std::string(reinterpret_cast<const char*>(identity->data()),identity->size());
  return "hash:"+big(hash);
}
std::string multimodal_cache_namespace(std::span<const MultimodalDataItem> items,
    std::optional<std::string_view> user_salt) {
  if(items.empty()) return user_salt?std::string(*user_salt):std::string();
  std::vector<std::string> ids;
  for(const auto& item:items) {
    if(!item.identity) throw std::invalid_argument("multimodal namespace requires full identities");
    ids.push_back(bytes({reinterpret_cast<const char*>(item.identity->data()),item.identity->size()}));
  }
  const auto value=structured(frame("tuple",{user_salt?str(*user_salt):"none",frame("tuple",ids)}));
  constexpr char hex[]="0123456789abcdef";
  std::string result="sglang-mm-v1:";
  for(unsigned char c:value) {result+=hex[c>>4];result+=hex[c&15];}
  return result;
}
}
