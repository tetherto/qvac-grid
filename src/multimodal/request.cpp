#include "qvac_grid/multimodal/multimodal.h"
#include <set>
#include <cctype>

namespace qvac_grid {
namespace {
const json::Value* optional(const json::Value& value,std::string_view key) {
  auto it=value.object().find(key);
  return it==value.object().end()?nullptr:&it->second;
}
}
void validate_image_source(std::string_view source) {
  // Inspect only a possible HTTP(S) scheme, never copy an inline image.
  const auto scheme=source.substr(0,6);
  std::string normalized(scheme);
  for(auto& c:normalized) c=static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  if(normalized.starts_with("http:") || normalized=="https:")
    throw std::invalid_argument("image URLs are not supported; send the image inline as base64 data");
}
ImageData parse_image_data(const json::Value& value) {
  ImageData result;
  if(value.is_string()) { result.url=value.string(); validate_image_source(result.url); return result; }
  const auto& object=value.object();
  if(auto it=object.find("format"); it!=object.end())
    throw std::invalid_argument("precomputed multimodal input is not supported");
  if(auto it=object.find("url"); it!=object.end()) result.url=it->second.string();
  else if(auto it=object.find("image"); it!=object.end()) result.url=it->second.string();
  else if(auto it=object.find("video"); it!=object.end()) result.url=it->second.string();
  else throw std::invalid_argument("image requires url or image");
  validate_image_source(result.url);
  if(auto it=object.find("detail"); it!=object.end()) {
    result.detail=it->second.string();
    if(result.detail=="default") result.detail="auto";
    static const std::set<std::string> details{"auto","low","high","default"};
    if(!details.contains(result.detail)) throw std::invalid_argument("invalid image detail");
  }
  if(auto it=object.find("content_hash"); it!=object.end() && !it->second.is_null()) result.content_hash=parse_mm_content_hash(it->second.string());
  static const std::set<std::string> envelope{"type","format","url","image","video","audio","content_hash"};
  for(const auto& [key,value]:object)
    if(!envelope.contains(key) && !value.is_null() && !(value.is_object() && value.object().empty()))
      result.options.emplace(key,value);
  return result;
}
void validate_chat_media_content(const json::Value& messages, bool is_multimodal) {
  if (is_multimodal) return;
  for (const auto& message : messages.array()) {
    const auto* content = optional(message, "content");
    if (!content || !content->is_array()) continue;
    for (const auto& part : content->array()) {
      if (!part.is_object()) continue;
      const auto* type = optional(part, "type");
      if (!type || !type->is_string()) continue;
      if (type->string() == "image_url" || type->string() == "video_url" ||
          type->string() == "audio_url")
        throw std::invalid_argument(
            "Model only supports text input; received unsupported content type '" +
            type->string() + "'.");
    }
  }
}

std::vector<ImageData> collect_chat_media(const json::Value& messages) {
  std::vector<ImageData> images;
  for(const auto& message:messages.array()) {
    const auto* content=optional(message,"content");
    if(!content || !content->is_array()) continue;
    for(const auto& part:content->array()) {
      const auto* type=optional(part,"type");
      if(!type) continue;
      if(type->string()=="image_url") images.push_back(parse_image_data(part.at("image_url")));
      else if(type->string()=="video_url") {
        const auto* payload=optional(part,"video_url");
        if(!payload) throw std::invalid_argument("video_url content requires video_url");
        auto media=parse_image_data(*payload);
        media.modality="video";images.push_back(std::move(media));
      }
      else if(type->string().find("audio")!=std::string::npos)
        throw std::invalid_argument("video/audio inputs are not supported");
    }
  }
  return images;
}
std::vector<ImageData> collect_generate_media(const json::Value& request) {
  for(auto key:{"audio_data"})
    if(const auto* v=optional(request,key); v && !v->is_null() && !(v->is_array() && v->array().empty()))
      throw std::invalid_argument("video/audio inputs are not supported");
  std::vector<ImageData> result;
  for (auto key:{"image_data","video_data"}) {
    const auto* data=optional(request,key);
    if(!data || data->is_null()) continue;
    auto append=[&](const json::Value& value) {
      auto item=parse_image_data(value);
      if(std::string_view(key)=="video_data") item.modality="video";
      result.push_back(std::move(item));
    };
    if(data->is_array()) for(const auto& value:data->array()) append(value);
    else append(*data);
  }
  return result;
}
std::vector<ImageData> collect_chat_images(const json::Value& messages) {
  auto media=collect_chat_media(messages);
  for(const auto& item:media) if(item.modality!="image") throw std::invalid_argument("video inputs are not supported");
  return media;
}
std::vector<ImageData> collect_generate_images(const json::Value& request) {
  auto media=collect_generate_media(request);
  for(const auto& item:media) if(item.modality!="image") throw std::invalid_argument("video inputs are not supported");
  return media;
}
} // namespace qvac_grid
