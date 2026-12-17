#include "qvac_grid/models/qwen3_vl/qwen_vl_video_processor.h"
#include "qvac_grid/models/qwen3_vl/qwen_vl_video_sampling.h"
#include <algorithm>
#include <cmath>
#include <fstream>

namespace qvac_grid {
namespace {
double even(double x) {
  const auto f=std::floor(x),d=x-f;
  return f+(d>0.5 || (d==0.5 && std::fmod(f,2)!=0));
}
std::pair<std::int64_t,std::int64_t> resize(std::int64_t h,std::int64_t w,
    std::int64_t factor,double minimum,double maximum,double frames=1,double rounded_frames=1,
    bool clamp_downscale=false) {
  if(h<=0 || w<=0 || factor<=0 || !std::isfinite(minimum) || !std::isfinite(maximum))
    throw std::invalid_argument("invalid video resize parameters");
  if(static_cast<double>(std::max(h,w))/std::min(h,w)>200)
    throw std::invalid_argument("absolute aspect ratio must be smaller than 200");
  auto rh=std::max<double>(factor,even(static_cast<double>(h)/factor)*factor);
  auto rw=std::max<double>(factor,even(static_cast<double>(w)/factor)*factor);
  if(rounded_frames*rh*rw>maximum) {
    const auto beta=std::sqrt(frames*h*w/maximum);
    rh=std::floor(h/beta/factor)*factor;rw=std::floor(w/beta/factor)*factor;
    // Only the configured HF video resize clamps after downscaling.
    if(clamp_downscale) {rh=std::max<double>(factor,rh);rw=std::max<double>(factor,rw);}
  } else if(rounded_frames*rh*rw<minimum) {
    const auto beta=std::sqrt(minimum/(frames*h*w));
    rh=std::ceil(h*beta/factor)*factor;rw=std::ceil(w*beta/factor)*factor;
  }
  if(!std::isfinite(rh) || !std::isfinite(rw) || rh<=0 || rw<=0)
    throw std::invalid_argument("invalid video resize result");
  return {static_cast<std::int64_t>(rh),static_cast<std::int64_t>(rw)};
}
} // namespace
VideoPreprocessOptions qwen_vl_video_preprocess_options(const VideoMetadata& metadata,
    const json::Value::Object& options,std::int64_t image_factor) {
  auto value=[&](const char* key,double fallback) {
    const auto it=options.find(key);return it==options.end()?fallback:it->second.number();
  };
  const auto count=qwen_vl_smart_nframes(options,metadata.total_frames,metadata.average_fps);
  VideoPreprocessOptions result;
  result.frame_indices=video_frame_indices(metadata.total_frames,count);
  const auto minimum=value("min_pixels",128*28*28);
  auto maximum=std::max(std::min(value("max_pixels",768*28*28),
      value("total_pixels",static_cast<std::int64_t>(128000*28*28*0.9))/count*2),
      static_cast<double>(static_cast<std::int64_t>(minimum*1.05)));
  maximum=std::min(value("max_pixels",maximum),maximum);
  if(options.contains("resized_height") && options.contains("resized_width"))
    std::tie(result.height,result.width)=resize(options.at("resized_height").integer(),
        options.at("resized_width").integer(),image_factor,4*28*28,16384*28*28);
  else std::tie(result.height,result.width)=resize(metadata.height,metadata.width,
      image_factor,minimum,maximum);
  return result;
}

std::pair<std::int64_t,std::int64_t> qwen_vl_video_smart_resize(std::int64_t frames,
    std::int64_t height,std::int64_t width,const VideoProcessorConfig& config,
    std::int64_t min_pixels,std::int64_t max_pixels,bool cap,std::int64_t max_video_tokens) {
  const auto factor=config.patch_size*config.merge_size;
  if(frames<config.temporal_patch_size || height<=0 || width<=0 || factor<=0)
    throw std::invalid_argument("video must contain at least temporal_patch_size frames");
  if(height<factor || width<factor) {
    const auto scale=std::max(static_cast<double>(factor)/height,static_cast<double>(factor)/width);
    height=static_cast<std::int64_t>(height*scale);width=static_cast<std::int64_t>(width*scale);
  }
  if(cap) max_pixels=std::max(std::min(max_video_tokens*factor*factor,max_pixels/frames),
      static_cast<std::int64_t>(min_pixels*1.05))*frames;
  return resize(height,width,factor,min_pixels,max_pixels,frames,
      even(static_cast<double>(frames)/config.temporal_patch_size)*config.temporal_patch_size,true);
}
QwenVLVideoProcessorConfig QwenVLVideoProcessorConfig::load(
    const std::filesystem::path& path,const json::Value::Object& kwargs) {
  // Transformers class defaults, then the checkpoint, then videos_kwargs.
  QwenVLVideoProcessorConfig out{{16,2,2,true,true,true,3,1.0/255.0,
      {0.5f,0.5f,0.5f},{0.5f,0.5f,0.5f}},128*32*32,32*32*768};
  json::Value saved;
  if(std::ifstream file(path/"processor_config.json");file) {
    const auto config=json::parse(std::string(std::istreambuf_iterator<char>(file),{}));
    if(auto it=config.object().find("video_processor");it!=config.object().end()) saved=it->second;
  }
  if(saved.is_null()) {
    auto filename=path/"video_preprocessor_config.json";
    if(!std::filesystem::exists(filename)) filename=path/"preprocessor_config.json";
    std::ifstream file(filename);
    if(!file) throw std::invalid_argument("missing video processor configuration");
    saved=json::parse(std::string(std::istreambuf_iterator<char>(file),{}));
  }
  auto apply=[&](const json::Value::Object& values,bool overrides) {
    // Request overrides drop the first-stage sampling/resize options: video
    // preprocessing consumed them and supplied complete source metadata.
    auto get=[&](const char* key)->const json::Value* {
      auto it=values.find(key);return it==values.end() || it->second.is_null()?nullptr:&it->second;
    };
    auto& c=out.processor;
    for(auto [key,target]:std::initializer_list<std::pair<const char*,std::int64_t*>>{
        {"patch_size",&c.patch_size},{"temporal_patch_size",&c.temporal_patch_size},
        {"merge_size",&c.merge_size},{"resample",&c.resample},{"max_video_tokens",&out.max_video_tokens}})
      if(auto v=get(key);v && (!overrides || std::string_view(key)!="max_video_tokens")) *target=v->integer();
    for(auto [key,target]:std::initializer_list<std::pair<const char*,bool*>>{
        {"do_resize",&c.do_resize},{"do_rescale",&c.do_rescale},
        {"do_normalize",&c.do_normalize},{"cap_pixels_per_frame",&out.cap_pixels_per_frame}})
      if(auto v=get(key)) *target=v->boolean();
    if(auto v=get("rescale_factor")) c.rescale_factor=v->number();
    for(auto [key,target]:std::initializer_list<std::pair<const char*,std::vector<float>*>>{
        {"image_mean",&c.mean},{"image_std",&c.std}}) if(auto v=get(key)) {
      target->clear();
      if(v->is_number()) target->push_back(v->number());
      else for(const auto& x:v->array()) target->push_back(x.number());
    }
    if(auto v=get("size")) {
      if(auto it=v->object().find("shortest_edge");it!=v->object().end()) out.min_pixels=it->second.integer();
      if(auto it=v->object().find("longest_edge");it!=v->object().end()) out.max_pixels=it->second.integer();
    }
    if(!overrides) {
      if(auto v=get("min_pixels")) out.min_pixels=v->integer();
      if(auto v=get("max_pixels")) out.max_pixels=v->integer();
    }
  };
  apply(saved.object(),false);apply(kwargs,true);
  (void)VideoProcessor(out.processor);
  if(out.min_pixels<=0 || out.max_pixels<=0) throw std::invalid_argument("invalid video size configuration");
  return out;
}
} // namespace qvac_grid
