#include "qvac_grid/models/glm5_next/glm5_next_vision.h"
#include "qvac_grid/layers/attention/vision_attention.h"
#include "qvac_grid/layers/attention/vision_attention_backend.h"
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime_api.h>
#include "qvac_grid/layers/norm/rms_norm.h"
#include "qvac_grid/layers/norm/layer_norm.h"
#include "qvac_grid/layers/rotary_embedding.h"
#include <algorithm>
#include <cmath>
#include <limits>

namespace qvac_grid {
namespace {
LinearOptions options(LinearOptions o,const std::string& prefix,bool bias) {
  o.prefix=prefix;o.bias=bias;o.skip_bias_add=false;return o;
}
// CPU construction supports the weight/shape differential test; GPU execution
// uses existing shared package kernels, including residual fusion.
class VisionRMSNorm {
 public:
  VisionRMSNorm(ModelWeights& weights,const std::string& name,std::int64_t width,
      double eps,const at::Device& device,const PackageKernels* kernels,bool residual=false):eps_(eps) {
    if(device.is_cuda()) {
      if(!kernels)throw std::invalid_argument("GLM vision RMSNorm requires package kernels");
      gpu_=std::make_unique<RMSNorm>(weights,name,width,eps,*kernels,device,residual);
    }else {
      cpu_weight_=at::empty({width},at::TensorOptions().device(device).dtype(at::kBFloat16));weights.add(name,cpu_weight_);
    }
  }
  at::Tensor forward(const at::Tensor& x) const {
    if(gpu_)return gpu_->forward(x);
    auto f=x.to(at::kFloat);return (f*at::rsqrt(f.square().mean(-1,true)+eps_)*cpu_weight_).to(x.scalar_type());
  }
  void forward_residual(at::Tensor& x,at::Tensor& residual) const {
    if(gpu_){gpu_->forward_residual(x,residual);return;}
    auto sum=x.to(at::kFloat)+residual.to(at::kFloat);
    residual=sum.to(residual.scalar_type());x=(sum*at::rsqrt(sum.square().mean(-1,true)+eps_)*cpu_weight_).to(x.scalar_type());
  }
 private:
  double eps_;
  at::Tensor cpu_weight_;
  std::unique_ptr<RMSNorm> gpu_;
};
class VisionLayerNorm {
 public:
  VisionLayerNorm(ModelWeights& weights,const std::string& prefix,std::int64_t width,
      const at::Device& device,const PackageKernels* kernels) {
    if(device.is_cuda()) {
      if(!kernels)throw std::invalid_argument("GLM merger LayerNorm requires package kernels");
      gpu_=std::make_unique<LayerNorm>(weights,prefix,width,1e-6,*kernels,device);
    }else {
      weight_=at::empty({width},at::TensorOptions().device(device).dtype(at::kFloat));bias_=at::empty_like(weight_);
      weights.add(prefix+".weight",weight_);weights.add(prefix+".bias",bias_);
    }
  }
  at::Tensor forward(const at::Tensor& x) const {
    return gpu_?gpu_->forward(x):at::layer_norm(x.to(at::kFloat),{weight_.numel()},weight_,bias_,1e-6).to(x.scalar_type());
  }
 private:
  at::Tensor weight_,bias_;
  std::unique_ptr<LayerNorm> gpu_;
};
at::Tensor clamped_swiglu(const at::Tensor& gate_up,double limit) {
  const auto chunks=gate_up.chunk(2,-1);
  // ATen expression with FP32 intermediates and one output cast. Component
  // differentials gate promotion/rounding before serving activation.
  auto gate=chunks[0].to(at::kFloat).clamp_max(limit),up=chunks[1].to(at::kFloat).clamp(-limit,limit);
  return (at::silu(gate)*up).to(gate_up.scalar_type());
}
class VisionMLP {
 public:
  VisionMLP(ModelWeights& weights,std::int64_t width,std::int64_t intermediate,
      LinearOptions o,const std::string& prefix,bool bias,double limit):limit_(limit),
      gate_up_(width,{intermediate,intermediate},options(o,prefix+".gate_up_proj",bias)),
      down_(intermediate,width,options(o,prefix+".down_proj",bias),true,false) {
    weights.add(gate_up_,prefix+".gate_up_proj");weights.add(down_,prefix+".down_proj");
  }
  at::Tensor forward(const at::Tensor& x,const Glm5NextVisionModel::Reduce& reduce) const {
    return reduce(down_.forward(clamped_swiglu(gate_up_.forward(x),limit_)));
  }
 private:
  double limit_;
  MergedColumnParallelLinear gate_up_;
  RowParallelLinear down_;
};
struct VisionBlock {
  VisionRMSNorm norm1,norm2;
  VisionAttention attention;
  VisionMLP mlp;
  VisionBlock(ModelWeights& weights,const json::Value& c,LinearOptions o,const std::string& prefix):
      norm1(weights,prefix+".norm1.weight",c.at("hidden_size").integer(),c.at("rms_norm_eps").number(),o.device,o.kernels),
      norm2(weights,prefix+".norm2.weight",c.at("hidden_size").integer(),c.at("rms_norm_eps").number(),o.device,o.kernels,true),
      attention(weights,c.at("hidden_size").integer(),c.at("num_heads").integer(),c.at("num_heads").integer(),
          c.at("hidden_size").integer()/c.at("num_heads").integer(),o,prefix+".attn",
          VisionAttentionOptions{.qkv_bias=c.at("attention_bias").boolean(),.proj_bias=true,
              .qk_normalization_by_head_size=true,.layer_norm_eps=1e-6}),
      mlp(weights,c.at("hidden_size").integer(),c.at("intermediate_size").integer(),o,prefix+".mlp",true,c.at("swiglu_limit").number()) {}
  at::Tensor forward(const at::Tensor& x,const VisionAttentionMetadata& metadata,
      const at::Tensor& cos,const at::Tensor& sin,const VisionQkvBackend& ops,const Glm5NextVisionModel::Reduce& reduce) const {
    auto hidden=x.reshape({-1,x.size(-1)});
    auto residual=attention.forward(norm1.forward(hidden).unsqueeze(0),metadata,cos,sin,ops,reduce).reshape(hidden.sizes());
    norm2.forward_residual(hidden,residual);
    return (residual+mlp.forward(hidden,reduce)).reshape(x.sizes());
  }
};
} // namespace

struct Glm5NextVisionInput {
  at::Tensor pixels,cos,sin;
  VisionAttentionMetadata attention;
};
struct Glm5NextVisionModel::Impl {
  at::Device device;
  LinearParallelGroup group;
  std::int64_t hidden,heads,patch,temporal,channels,spatial,output;
  at::Tensor patch_weight,patch_bias,down_weight,down_bias;
  std::vector<std::unique_ptr<VisionBlock>> blocks;
  std::unique_ptr<VisionRMSNorm> post_norm;
  std::unique_ptr<ReplicatedLinear> projection;
  std::unique_ptr<VisionLayerNorm> projection_norm;
  std::unique_ptr<VisionMLP> merger;
  std::shared_ptr<RotaryEmbedding> rope;
  std::shared_ptr<const VisionQkvBackend> attention;
  Impl(ModelWeights& weights,const Glm5NextConfig& config,const QuantizationConfig* quant,
      const at::Device& d,LinearParallelGroup g,const PackageKernels* kernels,const AutotuneTable* tuning):device(d),group(g) {
    const auto& c=config.vision_config();auto n=[&](const char* key){return c.at(key).integer();};
    hidden=n("hidden_size");heads=n("num_heads");patch=n("patch_size");temporal=n("temporal_patch_size");
    channels=n("in_channels");spatial=n("spatial_merge_size");output=n("out_hidden_size");
    if(hidden<=0 || heads<=0 || hidden%heads || (hidden/heads)%4 || g.world_size<=0 ||
        g.rank_in_group<0 || g.rank_in_group>=g.world_size || heads%g.world_size || n("intermediate_size")%g.world_size ||
        patch<=0 || temporal<=0 || channels<=0 || spatial<=0 || output<=0 || n("depth")<=0)
      throw std::invalid_argument("unsupported GLM vision geometry or TP partition");
    const auto storage=at::TensorOptions().device(device).dtype(at::kBFloat16);
    patch_weight=at::empty({hidden,channels,temporal,patch,patch},storage);patch_bias=at::empty({hidden},storage);
    weights.add("visual.patch_embed.proj.weight",patch_weight);weights.add("visual.patch_embed.proj.bias",patch_bias);
    LinearOptions o{.quant_config=quant,.device=device,.tp_group=g,.kernels=kernels,.tuning=tuning};
    for(std::int64_t i=0;i<n("depth");++i)blocks.push_back(std::make_unique<VisionBlock>(weights,c,o,"visual.blocks."+std::to_string(i)));
    auto replicated=options(o,"visual.merger.proj",false);replicated.tp_group={};
    projection=std::make_unique<ReplicatedLinear>(output,output,replicated);weights.add(*projection,"visual.merger.proj");
    projection_norm=std::make_unique<VisionLayerNorm>(weights,"visual.merger.post_projection_norm",output,device,kernels);
    const auto& object=c.object();const auto it=object.find("projection_intermediate_size");
    const auto intermediate=it!=object.end() && !it->second.is_null()?it->second.integer():n("intermediate_size");
    merger=std::make_unique<VisionMLP>(weights,output,intermediate,o,"visual.merger",false,c.at("swiglu_limit").number());
    down_weight=at::empty({output,hidden,spatial,spatial},storage);down_bias=at::empty({output},storage);
    weights.add("visual.downsample.weight",down_weight);weights.add("visual.downsample.bias",down_bias);
    post_norm=std::make_unique<VisionRMSNorm>(weights,"visual.post_layernorm.weight",hidden,c.at("rms_norm_eps").number(),device,kernels);
    const auto dim=hidden/heads;
    rope=get_rope({.head_size=dim,.rotary_dim=dim/2,.max_position=Glm5NextConfig::vision_rope_initial_positions,
        .base=10000.0,.is_neox_style=true,.device=device});
  }
  void require_reduce(const Reduce& reduce) const {
    if(!reduce)throw std::invalid_argument("GLM vision requires the target model's TP reduction");
  }
};
Glm5NextVisionModel::Glm5NextVisionModel(ModelWeights& weights,const Glm5NextConfig& config,
    const QuantizationConfig* quant,const at::Device& device,LinearParallelGroup group,
    const PackageKernels* kernels,const AutotuneTable* tuning):
    impl_(std::make_unique<Impl>(weights,config,quant,device,group,kernels,tuning)) {}
Glm5NextVisionModel::~Glm5NextVisionModel()=default;
RotaryEmbedding& Glm5NextVisionModel::rotary_embedding() const { return *impl_->rope; }
std::int64_t Glm5NextVisionModel::omitted_resident_bytes(std::int64_t context,
    std::int64_t steps, std::int64_t drafts) const {
  return impl_->rope->omitted_resident_bytes(context, steps, drafts);
}
void Glm5NextVisionModel::prepare_attention(const PackageKernels& kernels,std::string_view mm_attention_backend) {
  const auto& c=*impl_;const auto package=kernels.package();
  if(!package)throw std::invalid_argument("GLM vision attention requires a kernel package");
  int major=0;C10_CUDA_CHECK(cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,kernels.device_index()));
  // VisionAttention gets no qkv_backend: the platform default applies.
  const auto local=c.heads/c.group.world_size,dim=c.hidden/c.heads;
  impl_->attention=make_vision_attention_backend(determine_vision_attention_backend(mm_attention_backend,{},major),
      kernels,{.architecture="Glm5NextForConditionalGeneration",.sm_target=package->manifest().target(),
          .tensor_parallel_size=c.group.world_size},
      {.dtype=at::kBFloat16,.heads=local,.kv_heads=local,.head_dim=dim,.head_dim_v=dim});
}
std::shared_ptr<const Glm5NextVisionInput> Glm5NextVisionModel::prepare(const at::Tensor& pixels,const Grid& grid) const {
  const auto& c=*impl_;if(grid.empty())throw std::invalid_argument("GLM vision image grid is empty");
  std::vector<std::int32_t> cu{0};std::vector<std::int64_t> positions;std::int64_t total=0;
  for(const auto& [t,h,w]:grid) {
    if(t<=0 || h<=0 || w<=0 || h%c.spatial || w%c.spatial || h>c.rope->options.max_position || w>c.rope->options.max_position ||
        h>std::numeric_limits<std::int32_t>::max()/w || t>(std::numeric_limits<std::int32_t>::max()-total)/(h*w))
      throw std::invalid_argument("GLM vision image grid is unsupported");
    for(std::int64_t frame=0;frame<t;++frame) {
      total+=h*w;cu.push_back(total);
      for(std::int64_t row=0;row<h;row+=c.spatial)for(std::int64_t col=0;col<w;col+=c.spatial)
        for(std::int64_t y=0;y<c.spatial;++y)for(std::int64_t x=0;x<c.spatial;++x){positions.push_back(row+y);positions.push_back(col+x);}
    }
  }
  if(pixels.dim()!=2 || pixels.size(0)!=total || pixels.size(1)!=c.channels*c.temporal*c.patch*c.patch)
    throw std::invalid_argument("GLM pixel_values and image_grid_thw disagree");
  auto ids=at::tensor(positions,at::TensorOptions().dtype(at::kLong)).to(c.device);
  const auto cache=c.rope->cos_sin_cache.index_select(0,ids);const auto half=cache.size(-1)/2;
  auto cos=cache.slice(-1,0,half).reshape({total,2*half});auto sin=cache.slice(-1,half).reshape({total,2*half});
  return std::make_shared<Glm5NextVisionInput>(Glm5NextVisionInput{pixels.to(c.device,at::kBFloat16),at::cat({cos,cos},-1),at::cat({sin,sin},-1),prepare_vision_attention_metadata(cu,c.device)});
}
at::Tensor Glm5NextVisionModel::patch_embed(const at::Tensor& x) const {
  return at::linear(x.to(impl_->patch_weight.options()),impl_->patch_weight.flatten(1),impl_->patch_bias);
}
at::Tensor Glm5NextVisionModel::block(std::size_t i,const at::Tensor& x,const Glm5NextVisionInput& p,const Reduce& reduce) const {
  impl_->require_reduce(reduce);if(!impl_->attention)throw std::logic_error("GLM vision attention must be prepared before forward");
  return impl_->blocks.at(i)->forward(x,p.attention,p.cos,p.sin,*impl_->attention,reduce);
}
at::Tensor Glm5NextVisionModel::post_layernorm(const at::Tensor& x) const {return impl_->post_norm->forward(x);}
at::Tensor Glm5NextVisionModel::downsample(const at::Tensor& x) const {
  const auto& c=*impl_;
  // A non-overlapping patch convolution as a matmul: NCHW patch order.
  auto patch=x.reshape({-1,c.spatial,c.spatial,c.hidden}).permute({0,3,1,2}).reshape({-1,c.hidden*c.spatial*c.spatial});
  return at::linear(patch,c.down_weight.flatten(1),c.down_bias);
}
at::Tensor Glm5NextVisionModel::merge(const at::Tensor& x,const Reduce& reduce) const {
  impl_->require_reduce(reduce);
  auto hidden=impl_->projection->forward(x);hidden=at::gelu(impl_->projection_norm->forward(hidden),"none");
  return impl_->merger->forward(hidden,reduce);
}
at::Tensor Glm5NextVisionModel::forward(const Glm5NextVisionInput& p,const Reduce& reduce) const {
  auto x=patch_embed(p.pixels).unsqueeze(1);
  for(std::size_t i=0;i<impl_->blocks.size();++i)x=block(i,x,p,reduce);
  return merge(downsample(post_layernorm(x)),reduce);
}
} // namespace qvac_grid
