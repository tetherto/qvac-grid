#include "qvac_grid/models/deepseek_v41/deepseek_v41_vision.h"
#include "qvac_grid/models/deepseek_v41/deepseek_v41_config.h"
#include "qvac_grid/layers/attention/vision_attention_backend.h"
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime_api.h>
#include <ATen/ops/im2col.h>
#include <limits>

namespace qvac_grid {
namespace {
at::Tensor norm(const at::Tensor& input,const at::Tensor& weight) {
  // Native float32 RMS norm, not fused BF16 RMS.
  auto x=input.contiguous().to(at::kFloat);
  x=x*at::rsqrt(x.pow(2).mean(-1,true)+1e-6);
  return (x*weight).to(input.scalar_type());
}
at::Tensor rotary(const at::Tensor& input,const at::Tensor& cos,const at::Tensor& sin) {
  auto chunks=input.to(at::kFloat).chunk(2,-1);
  auto c=cos.unsqueeze(1),s=sin.unsqueeze(1);
  return at::cat({chunks[0]*c-chunks[1]*s,chunks[1]*c+chunks[0]*s},-1).to(input.scalar_type());
}
LinearOptions options(const at::Device& device,const PackageKernels* kernels,
                      const std::string& prefix,bool bias) {
  return {.bias=bias,.params_dtype=at::kBFloat16,.prefix=prefix,
          .device=device,.tp_group={},.kernels=kernels};
}
at::Tensor plain(ModelWeights& weights,const std::string& name,
                 std::vector<std::int64_t> shape,const at::Device& device,
                 at::ScalarType dtype=at::kFloat) {
  auto tensor=at::empty(shape,at::TensorOptions().device(device).dtype(dtype));
  weights.add(name,tensor);return tensor;
}
std::unique_ptr<ReplicatedLinear> linear(ModelWeights& weights,const std::string& prefix,
    std::int64_t in,std::int64_t out,bool bias,const at::Device& device,const PackageKernels* kernels) {
  auto layer=std::make_unique<ReplicatedLinear>(in,out,options(device,kernels,prefix,bias));
  weights.add(*layer,prefix);return layer;
}
struct Block {
  at::Tensor norm1,norm2;
  std::unique_ptr<VisionAttention> attention;
  std::unique_ptr<ReplicatedLinear> w1,w2;
  Block(ModelWeights& weights,const json::Value& config,const at::Device& device,
        const PackageKernels* kernels,const std::string& prefix) {
    const auto width=config.at("vision_dim").integer(),heads=config.at("vision_n_heads").integer();
    norm1=plain(weights,prefix+".norm1.weight",{width},device);
    norm2=plain(weights,prefix+".norm2.weight",{width},device);
    VisionAttentionOptions a;a.position_applier=deepseek_v41_vision_rotary;
    attention=std::make_unique<VisionAttention>(weights,width,heads,heads,width/heads,
        options(device,kernels,prefix+".attn",true),prefix+".attn",std::move(a));
    auto intermediate=config.at("vision_inter_dim").integer();
    w1=linear(weights,prefix+".mlp.w1",width,2*intermediate,false,device,kernels);
    w2=linear(weights,prefix+".mlp.w2",intermediate,width,false,device,kernels);
  }
  at::Tensor forward(const at::Tensor& input,const VisionAttentionMetadata& metadata,
      const at::Tensor& cos,const at::Tensor& sin,const VisionQkvBackend& ops) const {
    auto x=input+attention->forward(norm(input,norm1),metadata,cos,sin,ops,
                                  [](at::Tensor value){return value;});
    const auto gate_up=w1->forward(norm(x,norm2)).chunk(2,-1);
    return x+w2->forward(at::silu(gate_up[0])*gate_up[1]);
  }
};
} // namespace
std::pair<at::Tensor,at::Tensor> deepseek_v41_vision_rotary(const at::Tensor& q,
    const at::Tensor& k,const at::Tensor& cos,const at::Tensor& sin) {
  return {rotary(q,cos,sin),rotary(k,cos,sin)};
}
struct DeepseekV41VisionModel::Impl {
  json::Value config;
  at::Device device;
  std::int64_t width,patch_size,ratio,rope_dim,heads;
  double theta;
  std::unique_ptr<ReplicatedLinear> patch,w1,w2;
  std::vector<std::unique_ptr<Block>> blocks;
  at::Tensor final_norm,image_start,image_end,image_newline;
  std::shared_ptr<const VisionQkvBackend> attention;
  Impl(ModelWeights& weights,const json::Value& raw,const at::Device& d,const PackageKernels* kernels)
      :config(deepseek_v41_config_defaults(normalize_deepseek_v41_config(raw))),device(d),
       width(config.at("vision_dim").integer()),patch_size(config.at("vision_patch_size").integer()),
       ratio(config.at("vision_downsample_ratio").integer()),
       rope_dim(width/config.at("vision_n_heads").integer()/2),heads(config.at("vision_n_heads").integer()),theta(config.at("vision_rope_theta").number()) {
    if(width<=0 || patch_size<=0 || ratio<=0 || rope_dim<=0 || rope_dim%2 ||
       config.at("vision_n_layers").integer()<=0)
      throw std::invalid_argument("V4.1 vision requires positive checkpoint geometry and even rotary dimension");
    patch=linear(weights,"vision.patch_embed.proj",3*patch_size*patch_size,width,true,d,kernels);
    for(std::int64_t i=0;i<config.at("vision_n_layers").integer();++i)
      blocks.push_back(std::make_unique<Block>(weights,config,d,kernels,"vision.blocks."+std::to_string(i)));
    final_norm=plain(weights,"vision.norm.weight",{width},d);
    const auto hidden=config.at("hidden_size").integer();
    w1=linear(weights,"aligner.w1",width*ratio*ratio,hidden,true,d,kernels);
    w2=linear(weights,"aligner.w2",hidden,hidden,true,d,kernels);
    image_start=plain(weights,"image_start",{hidden},d,at::kBFloat16);
    image_end=plain(weights,"image_end",{hidden},d,at::kBFloat16);
    image_newline=plain(weights,"image_newline",{hidden},d,at::kBFloat16);
  }
};
DeepseekV41VisionModel::DeepseekV41VisionModel(ModelWeights& weights,const json::Value& config,
    const at::Device& device,const PackageKernels* kernels)
    :impl_(std::make_unique<Impl>(weights,config,device,kernels)) {}
DeepseekV41VisionModel::~DeepseekV41VisionModel()=default;
void DeepseekV41VisionModel::prepare_attention(const PackageKernels& kernels,KernelSelection selection,
    std::string_view mm_attention_backend) {
  int major=0;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,kernels.device_index()));
  // The encoder is replicated: every head is local.
  const auto dim=impl_->width/impl_->heads;
  impl_->attention=make_vision_attention_backend(
      determine_vision_attention_backend(mm_attention_backend,{},major),kernels,selection,
      {.dtype=at::kBFloat16,.heads=impl_->heads,.kv_heads=impl_->heads,.head_dim=dim,.head_dim_v=dim});
}
at::Tensor DeepseekV41VisionModel::patch_embed(const at::Tensor& patches) const {
  if(patches.dim()!=4 || patches.size(1)!=3 || patches.size(2)!=impl_->patch_size || patches.size(3)!=impl_->patch_size)
    throw std::invalid_argument("V4.1 vision requires checkpoint-sized RGB patches");
  return impl_->patch->forward(patches.flatten(1));
}
std::pair<at::Tensor,at::Tensor> DeepseekV41VisionModel::positions(std::int64_t h,std::int64_t w) const {
  if(h<=0 || w<=0 || h>std::numeric_limits<std::int32_t>::max()/w)
    throw std::invalid_argument("V4.1 vision grid exceeds FA sequence metadata");
  auto f=at::TensorOptions().dtype(at::kFloat);
  auto inv=at::reciprocal(at::pow(at::full({},impl_->theta,f),at::arange(0,impl_->rope_dim,2,f)/impl_->rope_dim));
  auto hs=at::arange(h).unsqueeze(1).expand({h,w}),ws=at::arange(w).unsqueeze(0).expand({h,w});
  auto frequencies=(at::stack({hs,ws},-1).reshape({-1,2,1}).to(at::kFloat)*inv).flatten(1);
  return {frequencies.cos().to(impl_->device),frequencies.sin().to(impl_->device)};
}
at::Tensor DeepseekV41VisionModel::block(std::size_t i,const at::Tensor& x,
    const VisionAttentionMetadata& metadata,const at::Tensor& cos,const at::Tensor& sin) const {
  if(!impl_->attention)throw std::logic_error("V4.1 vision attention package is not prepared");
  return impl_->blocks.at(i)->forward(x,metadata,cos,sin,*impl_->attention);
}
at::Tensor DeepseekV41VisionModel::normalize(const at::Tensor& x) const {return norm(x,impl_->final_norm);}
at::Tensor DeepseekV41VisionModel::align(const at::Tensor& input,std::int64_t h,std::int64_t w) const {
  if(h<=0 || w<=0 || input.dim()!=2 || input.size(0)!=h*w || input.size(1)!=impl_->width)
    throw std::invalid_argument("V4.1 aligner grid/input mismatch");
  const auto r=impl_->ratio;
  auto x=input.view({h,w,-1}).permute({2,0,1});
  x=at::constant_pad_nd(x,{0,(r-w%r)%r,0,(r-h%r)%r},0);
  x=at::im2col(x.unsqueeze(0),{r,r},{1,1},{0,0},{r,r}).squeeze(0).transpose(0,1);
  return impl_->w2->forward(at::gelu(impl_->w1->forward(x)));
}
at::Tensor DeepseekV41VisionModel::forward(const at::Tensor& patches,std::int64_t h,std::int64_t w) const {
  auto x=patch_embed(patches);if(x.size(0)!=h*w)throw std::invalid_argument("V4.1 patch grid mismatch");
  auto [cos,sin]=positions(h,w);
  auto metadata=prepare_vision_attention_metadata({0,static_cast<std::int32_t>(x.size(0))},x.device());
  for(std::size_t i=0;i<impl_->blocks.size();++i)x=block(i,x,metadata,cos,sin);
  return align(normalize(x),h,w);
}
at::Tensor DeepseekV41VisionModel::image_span(const at::Tensor& patches,std::int64_t h,std::int64_t w) const {
  auto features=forward(patches,h,w);const auto r=impl_->ratio,lh=(h+r-1)/r,lw=(w+r-1)/r;
  auto rows=at::cat({features.view({lh,lw,-1}),impl_->image_newline.view({1,1,-1}).expand({lh,1,-1})},1).flatten(0,1);
  return at::cat({impl_->image_start.unsqueeze(0),rows,impl_->image_end.unsqueeze(0)},0);
}
} // namespace qvac_grid
