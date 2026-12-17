#include "qvac_grid/models/qwen3_vl/qwen_vl_processor.h"

#include <ATen/ops/_upsample_bicubic2d_aa.h>
#include <ATen/ops/_upsample_bilinear2d_aa.h>
#include <ATen/ops/upsample_nearest2d.h>
#include <ATen/ops/_upsample_nearest_exact2d.h>
#include <ATen/Version.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <set>

namespace qvac_grid {
namespace {
json::Value read_json(const std::filesystem::path& path) {
  std::ifstream stream(path);
  if(!stream) throw std::invalid_argument("missing processor configuration: "+path.string());
  return json::parse(std::string(std::istreambuf_iterator<char>(stream),{}));
}
const json::Value* optional(const json::Value::Object& object,std::string_view key) {
  auto it=object.find(key); return it==object.end()?nullptr:&it->second;
}
std::vector<float> floats(const json::Value& v) {
  if(v.is_number()) return {static_cast<float>(v.number())};
  std::vector<float> result;
  for(const auto& x:v.array()) result.push_back(x.number());
  return result;
}
MultimodalTensor transport(at::Tensor tensor) {
  tensor=tensor.to(at::kCPU).contiguous();
  MultimodalTensor result;
  result.dtype=tensor.scalar_type()==at::kLong?"int64":"float32";
  result.shape=tensor.sizes().vec();
  const auto* bytes=static_cast<const std::byte*>(tensor.const_data_ptr());
  result.data.assign(bytes,bytes+tensor.nbytes());
  return result;
}
at::Tensor resize(at::Tensor image,std::int64_t h,std::int64_t w,std::int64_t mode) {
  if(image.size(1)==h && image.size(2)==w) return image.unsqueeze(0);
  // Transformers 5.19 uses torchvision v2 resize_image, whose CPU bicubic
  // and nearest paths pass uint8 directly into ATen.
  auto value=image.unsqueeze(0);
  if (image.is_cuda()) {
    if (mode==0) return at::_upsample_nearest_exact2d(value,{h,w});
    value=value.to(at::kFloat);
    if (mode==3) value=at::_upsample_bicubic2d_aa(value,{h,w},false);
    else if (mode==2) value=at::_upsample_bilinear2d_aa(value,{h,w},false);
    else throw std::invalid_argument("native image processor does not support requested resample");
    if (mode==3) value.clamp_(0,255);
    return value.round().to(at::kByte);
  }
  if(mode==3) return at::_upsample_bicubic2d_aa(value,{h,w},false);
  if(mode==0) return at::_upsample_nearest_exact2d(value,{h,w});
  if(mode==2) {
    const auto capability=at::get_cpu_capability();
    bool native=capability=="AVX2" || capability=="AVX512";
#if defined(__aarch64__) || defined(__arm64__)
    native=true;
#endif
    if(native) return at::_upsample_bilinear2d_aa(value,{h,w},false);
  }
  value=value.to(at::kFloat);
  if(mode==2) value=at::_upsample_bilinear2d_aa(value,{h,w},false);
  else throw std::invalid_argument("native image processor does not support requested resample");
  return value.round().to(at::kByte);
}
} // namespace

QwenVLProcessorConfig QwenVLProcessorConfig::load(const std::filesystem::path& path) {
  const auto config=read_json(path/"config.json");
  const auto p=read_json(path/"preprocessor_config.json");
  const auto& o=p.object();
  QwenVLProcessorConfig c;
  c.patch_size=p.at("patch_size").integer(); c.temporal_patch_size=p.at("temporal_patch_size").integer();
  c.merge_size=p.at("merge_size").integer();
  c.min_pixels=p.at("size").at("shortest_edge").integer(); c.max_pixels=p.at("size").at("longest_edge").integer();
  c.mean=floats(p.at("image_mean")); c.std=floats(p.at("image_std"));
  c.image_token_id=config.at("image_token_id").integer();
  c.vision_start_token_id=config.at("vision_start_token_id").integer();
  c.vision_end_token_id=config.at("vision_end_token_id").integer();
  c=c.with_kwargs(o); c.validate(); return c;
}
QwenVLProcessorConfig QwenVLProcessorConfig::with_kwargs(const json::Value::Object& kwargs) const {
  auto c=*this;
  for(auto [key,target]:std::initializer_list<std::pair<const char*,std::int64_t*>>{
      {"patch_size",&c.patch_size},{"temporal_patch_size",&c.temporal_patch_size},
      {"merge_size",&c.merge_size},{"min_pixels",&c.min_pixels},{"max_pixels",&c.max_pixels},{"resample",&c.resample}})
    if(const auto* v=optional(kwargs,key);v && !v->is_null()) *target=v->integer();
  if(const auto* size=optional(kwargs,"size")) {
    if(const auto* v=optional(size->object(),"shortest_edge")) c.min_pixels=v->integer();
    if(const auto* v=optional(size->object(),"longest_edge")) c.max_pixels=v->integer();
  }
  // Deprecated min/max_pixels override size in Transformers 5.19.0.
  if(const auto* v=optional(kwargs,"min_pixels")) c.min_pixels=v->integer();
  if(const auto* v=optional(kwargs,"max_pixels")) c.max_pixels=v->integer();
  if(const auto* v=optional(kwargs,"rescale_factor")) c.rescale_factor=v->number();
  if(const auto* v=optional(kwargs,"image_mean")) c.mean=floats(*v);
  if(const auto* v=optional(kwargs,"image_std")) c.std=floats(*v);
  for(auto [key,target]:std::initializer_list<std::pair<const char*,bool*>>{
      {"do_resize",&c.do_resize},{"do_rescale",&c.do_rescale},{"do_normalize",&c.do_normalize}})
    if(const auto* v=optional(kwargs,key)) *target=v->boolean();
  if(const auto* v=optional(kwargs,"do_convert_rgb");v && !v->boolean())
    throw std::invalid_argument("native Qwen image processor requires RGB conversion");
  c.validate(); return c;
}
void QwenVLProcessorConfig::validate() const {
  if(patch_size<=0 || temporal_patch_size<=0 || merge_size<=0 || min_pixels<=0 || max_pixels<min_pixels ||
      !std::isfinite(rescale_factor) || rescale_factor<=0 || mean.empty() || mean.size()!=std.size())
    throw std::invalid_argument("invalid Qwen image processor configuration");
  if(mean.size()!=1 && mean.size()!=3) throw std::invalid_argument("RGB normalization requires one or three channels");
  for(float x:mean) if(!std::isfinite(x)) throw std::invalid_argument("invalid image mean");
  for(float x:std) if(!std::isfinite(x) || x==0) throw std::invalid_argument("invalid image std");
  for(auto id:{image_token_id,vision_start_token_id,vision_end_token_id})
    if(id<0 || id>=1000000) throw std::invalid_argument("image token overlaps multimodal padding namespace");
}
std::pair<std::int64_t,std::int64_t> qwen_vl_smart_resize(std::int64_t h,std::int64_t w,
    std::int64_t factor,std::int64_t min_pixels,std::int64_t max_pixels) {
  if(h<=0 || w<=0 || factor<=0 || min_pixels<=0 || max_pixels<min_pixels) throw std::invalid_argument("invalid image size");
  if(static_cast<double>(std::max(h,w))/std::min(h,w)>200) throw std::invalid_argument("absolute aspect ratio must be smaller than 200");
  // Python round is ties-to-even, independent of the host floating point mode.
  auto even=[](double x) { double f=std::floor(x),d=x-f; return static_cast<std::int64_t>(f+(d>0.5 || (d==0.5 && std::fmod(f,2)!=0))); };
  auto rh=even(static_cast<double>(h)/factor)*factor, rw=even(static_cast<double>(w)/factor)*factor;
  const double area=static_cast<double>(h)*w;
  if(static_cast<double>(rh)*rw>max_pixels) {
    double beta=std::sqrt(area/max_pixels);
    rh=std::max(factor,static_cast<std::int64_t>(std::floor(h/beta/factor))*factor);
    rw=std::max(factor,static_cast<std::int64_t>(std::floor(w/beta/factor))*factor);
  } else if(static_cast<double>(rh)*rw<min_pixels) {
    double beta=std::sqrt(min_pixels/area);
    rh=std::ceil(h*beta/factor)*factor; rw=std::ceil(w*beta/factor)*factor;
  }
  return {rh,rw};
}
QwenVLImageProcessor::QwenVLImageProcessor(QwenVLProcessorConfig c,at::Device device)
    :config_(std::move(c)),processing_device_(device) {
  config_.validate();
  if ((!device.is_cpu() && !device.is_cuda()) || (device.is_cuda() && device.index()<0))
    throw std::invalid_argument("Qwen preprocessing requires CPU or an indexed CUDA device");
}
std::string qwen_vl_processor_fingerprint(const std::filesystem::path& path,
    const json::Value& process_config,std::string_view backend,std::optional<std::string> revision) {
  const auto config=read_json(path/"config.json");
  const auto processor=read_json(path/"preprocessor_config.json");
  if(processor.at("processor_class").string()!="Qwen3VLProcessor")
    throw std::invalid_argument("Qwen image processor fingerprint requires checkpoint Qwen3VLProcessor");
  auto str=[](std::string v){return json::Value(std::move(v));};
  const json::Value empty(json::Value::Object{});
  const auto effective=process_config.is_null()?empty:process_config;
  auto section=[&](std::string_view key){const auto* p=optional(effective.object(),key);return p?*p:empty;};
  json::Value wrapper(json::Value::Object{
    {"wrapper_class",str("transformers.models.qwen3_vl.processing_qwen3_vl.Qwen3VLProcessor")},
    {"gpu_image_decode",json::Value(true)}, {"image_processor_backend",str(std::string(backend))},
    {"feature_transport",str("cpu")}, {"image_config",section("image")},
    {"video_config",section("video")}, {"audio_config",section("audio")}, {"wrapped_processor",json::Value()}});
  const auto rev=revision?str(*revision):json::Value();
  json::Value payload(json::Value::Object{
    {"transformers",str("5.19.0")},
    {"processor_class",str("sglang.srt.multimodal.processors.qwen_vl.QwenVLImageProcessor")},
    {"model_type",config.at("model_type")}, {"architectures",config.at("architectures")},
    {"model_config",config}, {"model_revision",rev}, {"processor_revision",rev}, {"disable_fast_image_processor",json::Value(backend=="pil")},
    {"mm_process_config",effective}, {"processor",std::move(wrapper)}, {"extra",empty}});
  return mm_content_digest(canonical_mm_json(payload));
}
MultimodalProcessorOutput QwenVLImageProcessor::process(std::string_view prompt,Tokenizer& tokenizer,
    const std::vector<at::Tensor>& images,const json::Value::Object& kwargs) const {
  return process(tokenizer.encode(prompt),images,kwargs);
}
MultimodalProcessorOutput QwenVLImageProcessor::process(const std::vector<std::uint32_t>& ids,
    const std::vector<at::Tensor>& images,const json::Value::Object& kwargs) const {
  auto output=compose(ids,prepare_artifact_batch(images,kwargs),kwargs);
  output.finalize();return output;
}
std::vector<MultimodalDataItem> QwenVLImageProcessor::prepare_artifact_batch(
    const std::vector<at::Tensor>& images,const json::Value::Object& kwargs) const {
  const auto c=config_.with_kwargs(kwargs);
  std::vector<MultimodalDataItem> result;
  for(const auto& image:images) {
    if(!image.device().is_cpu() || image.scalar_type()!=at::kByte || image.dim()!=3 || image.size(0)!=3)
      throw std::invalid_argument("Qwen processor requires CPU CHW RGB uint8 images");
    const auto [h,w]=c.do_resize?qwen_vl_smart_resize(image.size(1),image.size(2),c.patch_size*c.merge_size,c.min_pixels,c.max_pixels):std::pair(image.size(1),image.size(2));
    if(h<=0 || w<=0 || h%(c.patch_size*c.merge_size) || w%(c.patch_size*c.merge_size))
      throw std::invalid_argument("image dimensions must be divisible by patch_size * merge_size");
    const auto source=image.to(processing_device_);
    auto value=c.do_resize?resize(source,h,w,c.resample):source.unsqueeze(0);
    value=value.to(at::kFloat);
    value=normalization_.rescale_and_normalize(value,c.do_rescale,
        c.rescale_factor,c.do_normalize,c.mean,c.std);
    const auto gh=h/c.patch_size,gw=w/c.patch_size;
    auto patches=value.reshape({1,3,gh/c.merge_size,c.merge_size,c.patch_size,gw/c.merge_size,c.merge_size,c.patch_size})
        .permute({0,2,5,3,6,1,4,7}).unsqueeze(6)
        .expand({-1,-1,-1,-1,-1,-1,c.temporal_patch_size,-1,-1})
        .reshape({gh*gw,3*c.temporal_patch_size*c.patch_size*c.patch_size});
    MultimodalDataItem item;
    item.feature=transport(patches);
    item.model_specific_data.emplace("image_grid_thw",transport(at::tensor({1L,gh,gw},at::kLong).view({1,3})));
    result.push_back(std::move(item));
  }
  return result;
}
MultimodalProcessorOutput QwenVLImageProcessor::compose(
    const std::vector<std::uint32_t>& ids,std::vector<MultimodalDataItem> artifacts,
    const json::Value::Object& kwargs) const {
  const auto c=config_.with_kwargs(kwargs);
  MultimodalProcessorOutput result;
  result.im_token_id=c.image_token_id; result.im_start_id=c.vision_start_token_id; result.im_end_id=c.vision_end_token_id;
  result.mm_items=std::move(artifacts);
  std::vector<std::array<std::int64_t,3>> grids;
  for (auto& item:result.mm_items) {
    const auto& grid=item.model_specific_data.at("image_grid_thw");
    grid.validate();
    if (grid.dtype!="int64" || grid.shape!=std::vector<std::int64_t>{1,3})
      throw std::invalid_argument("Qwen image artifact requires one image grid");
    std::array<std::int64_t,3> values;
    std::memcpy(values.data(),grid.data.data(),sizeof(values));
    grids.push_back(values); item.offsets.clear();
  }
  std::size_t image_index=0;
  for(auto id:ids) {
    if(id!=c.image_token_id) { result.input_ids.push_back(id); continue; }
    if(image_index>=grids.size()) throw std::invalid_argument("image placeholders do not match images");
    const auto [t,h,w]=grids[image_index];
    const auto count=t*(h/c.merge_size)*(w/c.merge_size);
    const auto start=static_cast<std::int64_t>(result.input_ids.size());
    result.input_ids.insert(result.input_ids.end(),count,id);
    result.mm_items[image_index++].offsets.push_back({start,start+count-1});
  }
  if(image_index!=grids.size()) throw std::invalid_argument("image placeholders do not match images");
  result.padded_input_ids=pad_mm_tokens(result.input_ids,result.mm_items);
  std::array<std::vector<std::int64_t>,3> positions;
  std::int64_t st=0,next=0;
  auto text=[&](std::int64_t end) {
    for(auto i=st;i<end;++i,++next) for(auto& axis:positions) axis.push_back(next);
    st=end;
  };
  for(std::size_t i=0;i<grids.size();++i) {
    const auto [start,end]=result.mm_items[i].offsets.front(); text(start);
    const auto [t,gh,gw]=grids[i]; const auto h=gh/c.merge_size,w=gw/c.merge_size;
    for(std::int64_t a=0;a<t;++a) for(std::int64_t b=0;b<h;++b) for(std::int64_t d=0;d<w;++d) {
      positions[0].push_back(next+a); positions[1].push_back(next+b); positions[2].push_back(next+d);
    }
    next+=std::max({t,h,w}); st=end+1;
  }
  text(result.input_ids.size());
  result.mrope_position_delta=next-static_cast<std::int64_t>(result.input_ids.size());
  for(auto& axis:positions) result.mrope_positions.insert(result.mrope_positions.end(),axis.begin(),axis.end());
  result.validate(); return result;
}
} // namespace qvac_grid
