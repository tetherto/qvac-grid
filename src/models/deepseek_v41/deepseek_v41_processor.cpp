#include "qvac_grid/models/deepseek_v41/deepseek_v41_processor.h"
#include "qvac_grid/models/deepseek_v41/deepseek_v41_config.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>

namespace qvac_grid {
namespace {
// Pillow 13.0.0 libImaging/Resample.c (MIT-CMU; kernels/licenses/pillow.txt).
// The PIL backend rounds fixed-point horizontal and vertical passes
// independently. ATen's uint8 antialiased resize is not byte-equivalent.
struct ResizeTap {std::int64_t start;std::vector<std::int32_t> weights;};
constexpr int resize_precision=32-8-2;
std::vector<ResizeTap> resize_taps(std::int64_t input,std::int64_t output) {
  const double scale=double(static_cast<float>(input))/output;
  const double filter_scale=std::max(1.0,scale),support=2*filter_scale,inverse=1.0/filter_scale;
  std::vector<ResizeTap> taps; taps.reserve(output);
  for(std::int64_t i=0;i<output;++i) {
    const double center=(i+0.5)*scale;
    auto start=std::max<std::int64_t>(0,static_cast<std::int64_t>(center-support+0.5));
    auto stop=std::min<std::int64_t>(input,static_cast<std::int64_t>(center+support+0.5));
    std::vector<double> values;double sum=0;
    for(auto j=start;j<stop;++j) {
      const double x=std::abs((j-center+0.5)*inverse);
      const double weight=x<1?((1.5*x-2.5)*x*x+1):
          x<2?(((x-5)*x+8)*x-4)*-0.5:0;
      values.push_back(weight);sum+=weight;
    }
    ResizeTap tap{start,{}};tap.weights.reserve(values.size());
    for(auto value:values) {
      if(sum!=0)value/=sum;
      tap.weights.push_back(static_cast<std::int32_t>((value<0?-0.5:0.5)+value*(1<<resize_precision)));
    }
    taps.push_back(std::move(tap));
  }
  return taps;
}
at::Tensor pillow_resize_rgb(const at::Tensor& image,std::int64_t height,std::int64_t width) {
  if(height<=0 || width<=0)throw std::invalid_argument("V4.1 image resize requires positive dimensions");
  auto x=image.contiguous();const auto source_h=x.size(1),source_w=x.size(2);
  if(source_w!=width) {
    auto output=at::empty({3,source_h,width},image.options());const auto taps=resize_taps(source_w,width);
    const auto* input=x.const_data_ptr<std::uint8_t>();auto* dest=output.data_ptr<std::uint8_t>();
    for(std::int64_t c=0;c<3;++c)for(std::int64_t y=0;y<source_h;++y)for(std::int64_t w=0;w<width;++w) {
      const auto& tap=taps[w];std::int64_t value=1<<(resize_precision-1);
      for(std::size_t j=0;j<tap.weights.size();++j)
        value+=std::int64_t(input[(c*source_h+y)*source_w+tap.start+j])*tap.weights[j];
      dest[(c*source_h+y)*width+w]=std::clamp<std::int64_t>(value>>resize_precision,0,255);
    }
    x=std::move(output);
  }
  if(source_h!=height) {
    auto output=at::empty({3,height,width},image.options());const auto taps=resize_taps(source_h,height);
    const auto* input=x.const_data_ptr<std::uint8_t>();auto* dest=output.data_ptr<std::uint8_t>();
    for(std::int64_t c=0;c<3;++c)for(std::int64_t h=0;h<height;++h)for(std::int64_t w=0;w<width;++w) {
      const auto& tap=taps[h];std::int64_t value=1<<(resize_precision-1);
      for(std::size_t j=0;j<tap.weights.size();++j)
        value+=std::int64_t(input[(c*source_h+tap.start+j)*width+w])*tap.weights[j];
      dest[(c*height+h)*width+w]=std::clamp<std::int64_t>(value>>resize_precision,0,255);
    }
    x=std::move(output);
  }
  return x;
}
std::int64_t count(std::int64_t h,std::int64_t w){return h*(w+1)+2;}
MultimodalTensor transport(at::Tensor value) {
  value=value.cpu().contiguous();MultimodalTensor tensor;
  tensor.dtype=value.scalar_type()==at::kBFloat16?"bfloat16":"int64";
  tensor.shape=value.sizes().vec();auto* bytes=static_cast<const std::byte*>(value.const_data_ptr());
  tensor.data.assign(bytes,bytes+value.nbytes());return tensor;
}
std::int64_t integer(const MultimodalTensor& tensor) {
  tensor.validate();if(tensor.dtype!="int64" || tensor.data.size()!=sizeof(std::int64_t))
    throw std::invalid_argument("V4.1 image metadata requires one int64");
  std::int64_t value;std::memcpy(&value,tensor.data.data(),sizeof(value));return value;
}
} // namespace
DeepseekV41ImageConfig DeepseekV41ImageConfig::load(const std::filesystem::path& directory) {
  std::ifstream stream(directory/"config.json");if(!stream)throw std::invalid_argument("missing V4.1 image config");
  auto c=deepseek_v41_config_defaults(normalize_deepseek_v41_config(
      json::parse(std::string(std::istreambuf_iterator<char>(stream),{}))));
  DeepseekV41ImageConfig out{.patch_size=c.at("vision_patch_size").integer(),
      .downsample_ratio=c.at("vision_downsample_ratio").integer(),
      .max_image_tokens=c.at("vision_max_n_token").integer(),.min_pixels=c.at("vision_min_pixels").integer(),
      .image_token_id=c.at("image_token_id").integer()};
  if(!c.at("vision_max_wh_ratio").is_null())out.max_wh_ratio=c.at("vision_max_wh_ratio").number();
  out.validate();return out;
}
void DeepseekV41ImageConfig::validate() const {
  if(patch_size<=0 || downsample_ratio<=0 || max_image_tokens<4 || min_pixels<=0 || image_token_id<0 ||
     (max_wh_ratio && (!std::isfinite(*max_wh_ratio) || *max_wh_ratio<=0)))
    throw std::invalid_argument("invalid V4.1 image checkpoint geometry");
}
DeepseekV41ImageGrid deepseek_v41_plan_image_grid(std::int64_t original_width,std::int64_t original_height,
    const DeepseekV41ImageConfig& c) {
  c.validate();if(original_width<=0 || original_height<=0)throw std::invalid_argument("invalid V4.1 image size");
  double width=original_width,height=original_height;
  if(c.max_wh_ratio && width>height * *c.max_wh_ratio)width=height * *c.max_wh_ratio;
  if(width*height<c.min_pixels) {
    auto scale=std::sqrt(c.min_pixels/(width*height));
    width=std::int64_t(width*scale);height=std::int64_t(height*scale);
  }
  const auto p=c.patch_size,r=c.downsample_ratio;
  auto best_w=std::int64_t(std::ceil(width/p))*p,best_h=std::int64_t(std::ceil(height/p))*p;
  auto lh=(best_h/p+r-1)/r,lw=(best_w/p+r-1)/r;
  if(count(lh,lw)>c.max_image_tokens) {
    const auto aspect=height/width;
    const auto cell=p*r;
    auto max_w=std::sqrt((c.max_image_tokens-2)/aspect+0.25)-0.5,max_h=max_w*aspect;
    if(max_w<1){best_h=(c.max_image_tokens-2)/2*cell;best_w=cell;}
    else if(max_h<1){best_h=cell;best_w=(c.max_image_tokens-3)*cell;}
    else {
      auto beta=std::min(std::floor(max_w)*cell/width,std::floor(max_h)*cell/height);
      best_h=std::int64_t(std::floor(height*beta/p))*p;best_w=std::int64_t(std::floor(width*beta/p))*p;
    }
    lh=(best_h/p+r-1)/r;lw=(best_w/p+r-1)/r;
  }
  if(best_h<=0 || best_w<=0 || count(lh,lw)>c.max_image_tokens)
    throw std::invalid_argument("V4.1 image token budget cannot fit grid");
  return {best_h,best_w,lh,lw};
}
std::vector<std::int64_t> deepseek_v41_image_token_types(std::int64_t h,std::int64_t w) {
  if(h<=0 || w<=0)throw std::invalid_argument("invalid V4.1 language image grid");
  std::vector<std::int64_t> out{0};
  for(std::int64_t y=0;y<h;++y){out.insert(out.end(),w,1);out.push_back(2);}out.push_back(3);return out;
}
std::vector<MultimodalDataItem> DeepseekV41ImageProcessor::prepare_artifact_batch(
    const std::vector<at::Tensor>& images) const {
  std::vector<MultimodalDataItem> out;
  for(const auto& image:images) {
    if(!image.device().is_cpu() || image.scalar_type()!=at::kByte || image.dim()!=3 || image.size(0)!=3)
      throw std::invalid_argument("V4.1 PIL-equivalent processor requires CPU CHW RGB uint8");
    auto grid=deepseek_v41_plan_image_grid(image.size(2),image.size(1),config_);
    auto rh=grid.height,rw=grid.width;
    const bool stretch=config_.max_wh_ratio && image.size(2)>=*config_.max_wh_ratio*image.size(1);
    if(!stretch) {
      const auto aspect=double(image.size(2))/image.size(1),target=double(grid.width)/grid.height;
      if(aspect>target)rh=std::nearbyint(double(image.size(1))/image.size(2)*grid.width);
      else if(aspect<target)rw=std::nearbyint(double(image.size(2))/image.size(1)*grid.height);
    }
    auto x=pillow_resize_rgb(image,rh,rw);
    auto padded=at::full({3,grid.height,grid.width},127,image.options());
    const auto top=std::int64_t(std::nearbyint(double(grid.height-rh)/2)),left=std::int64_t(std::nearbyint(double(grid.width-rw)/2));
    padded.narrow(1,top,rh).narrow(2,left,rw).copy_(x);
    x=((padded.to(at::kFloat)/255-0.5)/0.5).to(at::kBFloat16);
    const auto p=config_.patch_size,h=grid.height/p,w=grid.width/p;
    x=x.reshape({3,h,p,w,p}).permute({1,3,0,2,4}).reshape({h*w,3,p,p});
    MultimodalDataItem item;item.feature=transport(x);
    item.model_specific_data.emplace("n_vit_h",transport(at::tensor(h,at::kLong)));
    item.model_specific_data.emplace("n_vit_w",transport(at::tensor(w,at::kLong)));
    out.push_back(std::move(item));
  }
  return out;
}
MultimodalProcessorOutput DeepseekV41ImageProcessor::compose(const std::vector<std::uint32_t>& ids,
    std::vector<MultimodalDataItem> artifacts) const {
  MultimodalProcessorOutput out;out.im_token_id=config_.image_token_id;out.mm_items=std::move(artifacts);
  std::size_t next=0;
  for(auto id:ids) {
    if(id!=config_.image_token_id){out.input_ids.push_back(id);continue;}
    if(next>=out.mm_items.size())throw std::invalid_argument("Image placeholders and images must match");
    auto& item=out.mm_items[next++];const auto h=integer(item.model_specific_data.at("n_vit_h")),w=integer(item.model_specific_data.at("n_vit_w")),r=config_.downsample_ratio;
    const auto tokens=count((h+r-1)/r,(w+r-1)/r),start=std::int64_t(out.input_ids.size());
    item.offsets={{start,start+tokens-1}};out.input_ids.insert(out.input_ids.end(),tokens,id);
  }
  if(next!=out.mm_items.size())throw std::invalid_argument("Image placeholders and images must match");
  out.padded_input_ids=pad_mm_tokens(out.input_ids,out.mm_items);out.validate();return out;
}
} // namespace qvac_grid
