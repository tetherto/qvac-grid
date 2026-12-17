#include "qvac_grid/multimodal/multimodal.h"
#include "qvac_grid/multimodal/multimodal_shared_memory.h"

#define MSGPACK_NO_BOOST
#include <msgpack.hpp>
#include <limits>

namespace qvac_grid {
namespace {
// Keep v1's exact wire layout, but pack feature storage directly and borrow
// raw MessagePack fields only until they have been copied into owned tensors.
struct TransportStream {
  const std::function<void(std::span<const std::byte>)>& sink;
  std::size_t size = 0;
  void write(const char* data, std::size_t count) {
    if (count == 0) return;
    if (count > std::numeric_limits<std::size_t>::max() - size)
      throw std::length_error("multimodal transport size overflow");
    size += count;
    if (sink) sink({reinterpret_cast<const std::byte*>(data), count});
  }
};
bool reference_bytes(msgpack::type::object_type, std::size_t, void*) { return true; }
const msgpack::object* array(const msgpack::object& value, std::size_t count) {
  if (value.type!=msgpack::type::ARRAY || value.via.array.size!=count)
    throw std::invalid_argument("invalid multimodal transport array");
  return value.via.array.ptr;
}
std::span<const std::byte> bytes(const msgpack::object& value) {
  if (value.type!=msgpack::type::STR)
    throw std::invalid_argument("invalid multimodal transport bytes");
  return {reinterpret_cast<const std::byte*>(value.via.str.ptr),value.via.str.size};
}
template<class P> void pack_bytes(P& packer,std::span<const std::byte> data) {
  if(data.size()>std::numeric_limits<std::uint32_t>::max())
    throw std::length_error("multimodal tensor exceeds MessagePack string size");
  const auto size=static_cast<std::uint32_t>(data.size());
  packer.pack_str(size);
  packer.pack_str_body(reinterpret_cast<const char*>(data.data()),size);
}
template<class P> void pack_tensor(P& packer,const MultimodalTensor& value) {
  packer.pack_array(3);packer.pack(value.dtype);packer.pack(value.shape);
  const auto handle=value.data.shared_handle();
  if(handle.process_id) {
    packer.pack_array(3);packer.pack(handle.process_id);packer.pack(handle.descriptor);
    packer.pack(value.data.size());
  } else pack_bytes(packer,value.data);
}
MultimodalTensor tensor(const msgpack::object& value,unsigned version) {
  const auto* fields=array(value,3);
  MultimodalTensor result;
  fields[0].convert(result.dtype);fields[1].convert(result.shape);
  if(version>=2 && fields[2].type==msgpack::type::ARRAY) {
    const auto* handle=array(fields[2],3);
    result.data=MultimodalSharedMemory::open(
        {handle[0].as<std::uint64_t>(),handle[1].as<std::uint64_t>()},handle[2].as<std::size_t>());
  } else {
    const auto data=bytes(fields[2]);result.data.assign(data.begin(),data.end());
  }
  return result;
}
} // namespace
std::size_t write_multimodal(const MultimodalProcessorOutput& value,
    const std::function<void(std::span<const std::byte>)>& sink) {
  value.validate();
  TransportStream buffer{sink};
  msgpack::packer<TransportStream> packer(buffer);
  bool shared=false,scoped=false;
  for(const auto& item:value.mm_items) {
    scoped|=item.processor_fingerprint.has_value();
    shared|=item.feature.data.shared_handle().process_id!=0;
    for(const auto& [_,tensor]:item.model_specific_data)
      shared|=tensor.data.shared_handle().process_id!=0;
  }
  packer.pack_array(9);packer.pack(scoped?3U:shared?2U:1U);
  packer.pack_array(value.mm_items.size());
  for(const auto& item:value.mm_items) {
    packer.pack_array(scoped?8:7);packer.pack(item.modality);packer.pack(item.hash);
    pack_bytes(packer,item.identity ? std::span<const std::byte>(*item.identity) : std::span<const std::byte>{});
    packer.pack(item.pad_values);packer.pack(item.offsets);pack_tensor(packer,item.feature);
    packer.pack_map(item.model_specific_data.size());
    for(const auto& [key,tensor]:item.model_specific_data) {packer.pack(key);pack_tensor(packer,tensor);}
    if(scoped) {
      if(item.processor_fingerprint) packer.pack(*item.processor_fingerprint);
      else packer.pack_nil();
    }
  }
  packer.pack(value.input_ids);packer.pack(value.padded_input_ids);
  packer.pack(value.im_token_id);packer.pack(value.im_start_id);packer.pack(value.im_end_id);
  packer.pack(value.mrope_positions);packer.pack(value.mrope_position_delta);
  return buffer.size;
}
std::vector<std::byte> serialize_multimodal(const MultimodalProcessorOutput& value) {
  std::vector<std::byte> buffer;
  buffer.reserve(write_multimodal(value));
  write_multimodal(value, [&](std::span<const std::byte> bytes) {
    buffer.insert(buffer.end(), bytes.begin(), bytes.end());
  });
  return buffer;
}
MultimodalProcessorOutput deserialize_multimodal(std::span<const std::byte> data) {
  std::size_t offset=0;
  const auto handle=msgpack::unpack(reinterpret_cast<const char*>(data.data()),data.size(),offset,reference_bytes);
  if(offset!=data.size()) throw std::invalid_argument("trailing multimodal transport bytes");
  const auto* fields=array(handle.get(),9);
  const auto version=fields[0].as<unsigned>();
  if(version!=1 && version!=2 && version!=3) throw std::invalid_argument("unsupported multimodal transport version");
  MultimodalProcessorOutput result;
  fields[2].convert(result.input_ids);fields[3].convert(result.padded_input_ids);
  fields[4].convert(result.im_token_id);fields[5].convert(result.im_start_id);fields[6].convert(result.im_end_id);
  fields[7].convert(result.mrope_positions);fields[8].convert(result.mrope_position_delta);
  const auto& items=fields[1];
  if(items.type!=msgpack::type::ARRAY) throw std::invalid_argument("invalid multimodal transport items");
  result.mm_items.reserve(items.via.array.size);
  for(std::size_t i=0;i<items.via.array.size;++i) {
    const auto* entry=array(items.via.array.ptr[i],version==3?8:7);
    MultimodalDataItem item;
    entry[0].convert(item.modality);entry[1].convert(item.hash);
    const auto identity=bytes(entry[2]);
    if(!identity.empty()) {
      const auto hash=item.hash;item.set_identity(identity);
      if(item.hash!=hash) throw std::invalid_argument("transport item hash disagrees with identity");
    }
    entry[3].convert(item.pad_values);entry[4].convert(item.offsets);
    item.feature=tensor(entry[5],version);
    if(entry[6].type!=msgpack::type::MAP) throw std::invalid_argument("invalid multimodal transport metadata");
    for(std::size_t j=0;j<entry[6].via.map.size;++j) {
      const auto& field=entry[6].via.map.ptr[j];
      if(!item.model_specific_data.emplace(field.key.as<std::string>(),tensor(field.val,version)).second)
        throw std::invalid_argument("duplicate multimodal transport metadata");
    }
    if(version==3 && entry[7].type!=msgpack::type::NIL)
      item.processor_fingerprint=parse_mm_content_hash(entry[7].as<std::string>());
    result.mm_items.push_back(std::move(item));
  }
  result.validate(); return result;
}
} // namespace qvac_grid
