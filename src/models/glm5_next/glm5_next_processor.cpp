#include "qvac_grid/models/glm5_next/glm5_next_processor.h"

#include <ATen/ops/_upsample_bicubic2d_aa.h>
#include <ATen/ops/_upsample_bilinear2d_aa.h>
#include <ATen/ops/_upsample_nearest_exact2d.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>

namespace qvac_grid {
namespace {
const json::Value* optional(const json::Value::Object& object,std::string_view key) {
  const auto i=object.find(key);return i==object.end() || i->second.is_null()?nullptr:&i->second;
}
json::Value read_json(const std::filesystem::path& path) {
  std::ifstream stream(path);
  if(!stream)throw std::invalid_argument("missing GLM processor config: "+path.string());
  return json::parse(std::string(std::istreambuf_iterator<char>(stream),{}));
}
std::vector<float> floats(const json::Value& value) {
  if(value.is_number())return {static_cast<float>(value.number())};
  std::vector<float> out;for(const auto& v:value.array())out.push_back(v.number());return out;
}
MultimodalTensor transport(at::Tensor value) {
  value=value.to(at::kCPU).contiguous();MultimodalTensor out;
  out.dtype=value.scalar_type()==at::kLong?"int64":"float32";out.shape=value.sizes().vec();
  const auto* data=static_cast<const std::byte*>(value.const_data_ptr());out.data.assign(data,data+value.nbytes());return out;
}
at::Tensor resize(const at::Tensor& image,std::int64_t h,std::int64_t w,std::int64_t mode) {
  auto x=image.unsqueeze(0);
  if(image.size(1)==h && image.size(2)==w)return x;
  // torchvision v2 resize_image: CPU bicubic has a native uint8 path;
  // CUDA casts uint8 to float, then clamps/rounds before the uint8 cast.
  const bool cast=image.is_cuda() && mode!=0;
  if(cast)x=x.to(at::kFloat);
  if(mode==3)x=at::_upsample_bicubic2d_aa(x,{h,w},false);
  else if(mode==2)x=at::_upsample_bilinear2d_aa(x,{h,w},false);
  else if(mode==0)return at::_upsample_nearest_exact2d(x,{h,w});
  else throw std::invalid_argument("unsupported GLM image resample");
  if(cast)return x.clamp(0,255).round().to(at::kByte);
  return x;
}
} // namespace

Glm5NextProcessorConfig Glm5NextProcessorConfig::load(const std::filesystem::path& path) {
  const auto root=read_json(path/"config.json"),processor=read_json(path/"processor_config.json");
  if(processor.at("processor_class").string()!="Glm5NextProcessor" ||
      processor.at("image_processor").at("image_processor_type").string()!="Glm5NextImageProcessor")
    throw std::invalid_argument("GLM image processing requires checkpoint Glm5NextProcessor/Glm5NextImageProcessor");
  Glm5NextProcessorConfig c;
  c.image_token_id=root.at("image_token_id").integer();c.image_start_token_id=root.at("image_start_token_id").integer();
  c.image_end_token_id=root.at("image_end_token_id").integer();c.spatial_merge_size=root.at("vision_config").at("spatial_merge_size").integer();
  return c.with_kwargs(processor.at("image_processor").object());
}
Glm5NextProcessorConfig Glm5NextProcessorConfig::with_kwargs(const json::Value::Object& kwargs) const {
  auto c=*this;
  for(auto [key,target]:std::initializer_list<std::pair<const char*,std::int64_t*>>{
      {"patch_size",&c.patch_size},{"temporal_patch_size",&c.temporal_patch_size},{"merge_size",&c.merge_size},
      {"patch_expand_factor",&c.patch_expand_factor},{"min_image_tokens",&c.min_image_tokens},
      {"max_image_tokens",&c.max_image_tokens},{"resample",&c.resample}})
    if(const auto* v=optional(kwargs,key))*target=v->integer();
  for(auto [key,target]:std::initializer_list<std::pair<const char*,bool*>>{
      {"do_resize",&c.do_resize},{"do_rescale",&c.do_rescale},{"do_normalize",&c.do_normalize}})
    if(const auto* v=optional(kwargs,key))*target=v->boolean();
  if(const auto* v=optional(kwargs,"rescale_factor"))c.rescale_factor=v->number();
  if(const auto* v=optional(kwargs,"image_mean"))c.mean=floats(*v);
  if(const auto* v=optional(kwargs,"image_std"))c.std=floats(*v);
  if(const auto* v=optional(kwargs,"do_convert_rgb");v && !v->boolean())
    throw std::invalid_argument("native GLM image processor requires RGB conversion");
  c.validate();return c;
}
void Glm5NextProcessorConfig::validate() const {
  if(patch_size<=0 || temporal_patch_size<=0 || merge_size<=0 || patch_expand_factor<=0 ||
      spatial_merge_size<=0 || min_image_tokens<=0 || max_image_tokens<min_image_tokens ||
      !std::isfinite(rescale_factor) || rescale_factor<=0 || mean.size()!=std.size() ||
      (mean.size()!=1 && mean.size()!=3))throw std::invalid_argument("invalid GLM image processor configuration");
  for(auto v:mean)if(!std::isfinite(v))throw std::invalid_argument("invalid GLM image mean");
  for(auto v:std)if(!std::isfinite(v) || v==0)throw std::invalid_argument("invalid GLM image std");
}
std::pair<std::int64_t,std::int64_t> glm5_next_smart_resize(
    std::int64_t height,std::int64_t width,const Glm5NextProcessorConfig& c) {
  c.validate();if(height<=0 || width<=0)throw std::invalid_argument("GLM image dimensions must be positive");
  const auto factor=c.patch_size*c.merge_size*c.patch_expand_factor;
  const double min_pixels=double(c.min_image_tokens)*c.temporal_patch_size*factor*factor;
  const double max_pixels=double(c.max_image_tokens)*c.temporal_patch_size*factor*factor;
  auto align=[&](std::int64_t v){return ((v+factor-1)/factor)*factor;};
  auto h=align(height),w=align(width);
  const auto budget=[&](std::int64_t a,std::int64_t b){return double(c.temporal_patch_size)*a*b;};
  if(budget(h,w)<min_pixels) {
    const auto scale=std::sqrt(min_pixels/(double(c.temporal_patch_size)*height*width));
    h=align(std::max<std::int64_t>(1,std::ceil(height*scale)));
    w=align(std::max<std::int64_t>(1,std::ceil(width*scale)));
  }
  if(budget(h,w)>max_pixels) {
    if(max_pixels<budget(factor,factor))throw std::invalid_argument("GLM image token budget cannot fit one aligned patch");
    std::int64_t low=1,high=height;h=w=factor;
    while(low<=high) {
      const auto content_height=(low+high)/2;
      const auto content_width=std::max<std::int64_t>(1,std::floor(double(width)*content_height/height));
      const auto a=align(content_height),b=align(content_width);
      if(budget(a,b)<=max_pixels){h=a;w=b;low=content_height+1;}else high=content_height-1;
    }
  }
  return {h,w};
}
Glm5NextImageProcessor::Glm5NextImageProcessor(Glm5NextProcessorConfig c,at::Device device)
    :config_(std::move(c)),processing_device_(device) {
  config_.validate();
  if(!device.is_cpu() && !device.is_cuda())throw std::invalid_argument("GLM preprocessing requires CPU or CUDA");
}
std::vector<MultimodalDataItem> Glm5NextImageProcessor::prepare_artifact_batch(
    const std::vector<at::Tensor>& images,const json::Value::Object& kwargs) const {
  const auto c=config_.with_kwargs(kwargs);std::vector<MultimodalDataItem> result;
  for(const auto& image:images) {
    if(image.scalar_type()!=at::kByte || image.dim()!=3 || image.size(0)!=3)
      throw std::invalid_argument("GLM processor requires CHW RGB uint8 images");
    auto source=image.to(processing_device_);
    auto value=source.unsqueeze(0);auto h=source.size(1),w=source.size(2);
    if(c.do_resize) {
      const auto [target_h,target_w]=glm5_next_smart_resize(h,w,c);
      double scale=std::min(double(target_h)/h,double(target_w)/w);
      const auto factor=c.patch_size*c.merge_size*c.patch_expand_factor;
      if(double(c.temporal_patch_size)*h*w>=double(c.temporal_patch_size)*factor*factor*c.min_image_tokens)
        scale=std::min(1.0,scale);
      const auto ch=std::max<std::int64_t>(1,std::min<std::int64_t>(target_h,std::floor(h*scale)));
      const auto cw=std::max<std::int64_t>(1,std::min<std::int64_t>(target_w,std::floor(w*scale)));
      value=resize(source,ch,cw,c.resample);
      value=at::constant_pad_nd(value,{0,target_w-cw,0,target_h-ch},0);h=target_h;w=target_w;
    }
    if(h%(c.patch_size*c.merge_size) || w%(c.patch_size*c.merge_size))
      throw std::invalid_argument("GLM canvas is not divisible by patch_size * merge_size");
    value=value.to(at::kFloat);
    value=normalization_.rescale_and_normalize(value,c.do_rescale,
        c.rescale_factor,c.do_normalize,c.mean,c.std);
    const auto gh=h/c.patch_size,gw=w/c.patch_size;
    auto patches=value.reshape({1,3,gh/c.merge_size,c.merge_size,c.patch_size,gw/c.merge_size,c.merge_size,c.patch_size})
        .permute({0,2,5,3,6,1,4,7}).unsqueeze(6).expand({-1,-1,-1,-1,-1,-1,c.temporal_patch_size,-1,-1})
        .reshape({gh*gw,3*c.temporal_patch_size*c.patch_size*c.patch_size});
    MultimodalDataItem item;item.feature=transport(patches);
    item.model_specific_data.emplace("image_grid_thw",transport(at::tensor({1L,gh,gw},at::kLong).view({1,3})));
    result.push_back(std::move(item));
  }
  return result;
}
MultimodalProcessorOutput Glm5NextImageProcessor::compose(const std::vector<std::uint32_t>& ids,
    std::vector<MultimodalDataItem> artifacts) const {
  MultimodalProcessorOutput result;result.im_token_id=config_.image_token_id;
  result.im_start_id=config_.image_start_token_id;result.im_end_id=config_.image_end_token_id;
  result.mm_items=std::move(artifacts);std::vector<std::array<std::int64_t,3>> grids;
  for(auto& item:result.mm_items) {
    const auto& grid=item.model_specific_data.at("image_grid_thw");grid.validate();
    if(grid.dtype!="int64" || grid.shape!=std::vector<std::int64_t>{1,3})
      throw std::invalid_argument("GLM image artifact requires one grid");
    std::array<std::int64_t,3> g;std::memcpy(g.data(),grid.data.data(),sizeof(g));
    if(g[0]!=1 || g[1]<=0 || g[2]<=0 || g[1]%config_.spatial_merge_size || g[2]%config_.spatial_merge_size)
      throw std::invalid_argument("GLM image grid does not match model merger geometry");
    grids.push_back(g);item.offsets.clear();
  }
  std::size_t index=0;
  for(auto id:ids) {
    if(id!=config_.image_token_id){result.input_ids.push_back(id);continue;}
    if(index>=grids.size())throw std::invalid_argument("GLM image placeholders do not match images");
    const auto [t,h,w]=grids[index];
    // HF replace_image_token uses the processor's stored merge_size, even
    // when request kwargs change patchification's merge_size.
    const auto count=t*h*w/(config_.merge_size*config_.merge_size);
    const auto start=std::int64_t(result.input_ids.size());result.input_ids.insert(result.input_ids.end(),count,id);
    result.mm_items[index++].offsets.push_back({start,start+count-1});
  }
  if(index!=grids.size())throw std::invalid_argument("GLM image placeholders do not match images");
  std::array<std::vector<std::int64_t>,3> axes;std::int64_t next=0;index=0;
  // get_rope_index_glm4v groups contiguous modality runs. Text (including
  // image boundary tokens) starts after the previous run's maximum axis.
  for(std::size_t start=0;start<result.input_ids.size();) {
    auto end=start+1;const bool image=result.input_ids[start]==config_.image_token_id;
    while(end<result.input_ids.size() && (result.input_ids[end]==config_.image_token_id)==image)++end;
    if(image) {
      if(index>=grids.size())throw std::invalid_argument("invalid GLM image position span");
      const auto [t,gh,gw]=grids[index++];const auto h=gh/config_.spatial_merge_size,w=gw/config_.spatial_merge_size;
      if(std::int64_t(end-start)!=t*h*w)throw std::invalid_argument("GLM contiguous image tokens do not match position grid");
      for(std::int64_t a=0;a<t;++a)for(std::int64_t b=0;b<h;++b)for(std::int64_t c=0;c<w;++c){
        axes[0].push_back(next+a);axes[1].push_back(next+b);axes[2].push_back(next+c);
      }
      next+=std::max({t,h,w});
    }else for(auto i=start;i<end;++i,++next)for(auto& axis:axes)axis.push_back(next);
    start=end;
  }
  for(auto& axis:axes)result.mrope_positions.insert(result.mrope_positions.end(),axis.begin(),axis.end());
  result.mrope_position_delta=next-std::int64_t(result.input_ids.size());
  result.padded_input_ids=pad_mm_tokens(result.input_ids,result.mm_items);result.validate();return result;
}
MultimodalProcessorOutput Glm5NextImageProcessor::process(const std::vector<std::uint32_t>& ids,
    const std::vector<at::Tensor>& images,const json::Value::Object& kwargs) const {
  auto output=compose(ids,prepare_artifact_batch(images,kwargs));
  output.finalize();return output;
}
} // namespace qvac_grid
