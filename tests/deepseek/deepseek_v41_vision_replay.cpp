#include "qvac_grid/models/deepseek_v41/deepseek_v41_vision.h"
#include "qvac_grid/models/deepseek_v41/deepseek_v41_weight_mapping.h"
#include "qvac_grid/models/deepseek_v41/deepseek_v41_multimodal.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"
#include "qvac_grid/kernels/package_kernels.h"
#include <c10/cuda/CUDAGuard.h>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <set>
using namespace qvac_grid;
int main(int argc,char** argv) {
  try {
    const auto* model=std::getenv("QVAC_GRID_TEST_DEEPSEEK_V41_MODEL");
    const bool cpu=argc==2 && std::string_view(argv[1])=="--cpu";
    const auto* fixture=std::getenv("QVAC_GRID_TEST_DEEPSEEK_V41_VISION_FIXTURE");
    const auto* manifest=std::getenv("QVAC_GRID_TEST_DEEPSEEK_V41_VISION_MANIFEST");
    if(!model || (!cpu && (!fixture || !manifest))) {
      std::cout<<"QVAC_GRID_TEST_SKIPPED: V4.1 checkpoint and vision fixtures/package required\n";return 77;
    }
    std::ifstream file(std::filesystem::path(model)/"config.json");
    auto config=json::parse(std::string(std::istreambuf_iterator<char>(file),{}));
    const at::Device device(cpu?at::kCPU:at::kCUDA, cpu?-1:0);
    std::unique_ptr<c10::cuda::CUDAGuard> guard;
    if(!cpu)guard=std::make_unique<c10::cuda::CUDAGuard>(device);
    ModelWeights weights;DeepseekV41VisionModel vision(weights,config,device);
    TorchCheckpoint checkpoint(model);std::set<std::string> loaded;
    for(const auto& name:checkpoint.tensor_names()) {
      auto mapped=deepseek_v41_remap_weight_name(name);
      const auto found=weights.parameters.find(mapped);if(found==weights.parameters.end())continue;
      const auto info=checkpoint.view(name);
      if(info.sizes()!=found->second->data.sizes())throw std::runtime_error("vision shape mismatch: "+name);
      if(cpu) {
        // Vision RMSNorm weights are FP32 even when the serialized checkpoint
        // is BF16; they are converted on copy.
        const auto expected=mapped.starts_with("vision.") && mapped.find("norm")!=std::string::npos
            ? at::kFloat : info.scalar_type();
        if(expected!=found->second->data.scalar_type())throw std::runtime_error("vision dtype mismatch: "+name);
      } else {
        auto& param=*found->second;param.weight_loader(param,info,{});weights.note_loaded(mapped,{});
      }
      loaded.insert(mapped);
    }
    if(loaded.size()!=weights.parameters.size())throw std::runtime_error("unbound V4.1 vision parameters");
    if(cpu){
      const auto image_id=config.at("image_token_id").integer();MultimodalDataItem item;item.set_hash(1729);
      auto ids=at::tensor({7L,item.pad_values[0],9L},at::kLong),original=ids.clone();
      auto predecessors=at::tensor({item.pad_values[1],item.pad_values[2],2L},at::kLong).view({1,3});
      auto before=predecessors.clone();auto mapped=deepseek_v41_language_ids(ids,image_id);
      auto history=deepseek_v41_language_ids(predecessors,image_id);
      if(!at::equal(ids,original) || !at::equal(predecessors,before) ||
         mapped[1].item<std::int64_t>()!=image_id || history[0][0].item<std::int64_t>()!=image_id ||
         history[0][1].item<std::int64_t>()!=image_id || history[0][2].item<std::int64_t>()!=2)
        throw std::runtime_error("V4.1 model/history ID mapping damaged scheduler cache identity");
      std::cout<<"PASS "<<loaded.size()<<" exact replicated vision parameter shapes/dtypes and independent model/history IDs\n";return 0;
    }
    weights.finish(loaded);
    auto shared=std::make_shared<const AotKernelPackage>(KernelManifest::from_file(manifest),std::filesystem::path(manifest).parent_path());
    const auto& package=*shared;
    const KernelArtifactRecord* record=nullptr;
    for(const auto& item:package.manifest().artifacts())
      if(item.operation=="sgl_kernel_fwd" && item.abi_kind=="c10_dispatcher") {
        if(record)throw std::runtime_error("ambiguous vision FA package");record=&item;
      }
    if(!record)throw std::runtime_error("missing vision FA package");
    // The pinned reference is FA3 (SM9x).
    PackageKernels kernels(shared,device.index());
    vision.prepare_attention(kernels,{.architecture=record->architecture,.sm_target=record->sm_target,
                                     .tensor_parallel_size=record->tensor_parallel_size},"fa3");
    TorchCheckpoint reference(fixture);std::size_t checks=0,cases=0;
    auto exact=[&](const at::Tensor& x,const std::string& name) {
      auto y=reference.load(name,device);
      if(name.ends_with(".cos") || name.ends_with(".sin"))y=y.squeeze(1);
      if(x.sizes()!=y.sizes() || x.scalar_type()!=y.scalar_type() || !at::equal(x.contiguous().view(at::kByte),y.contiguous().view(at::kByte))) {
        if(x.sizes()==y.sizes())std::cerr<<name<<" max_abs="<<(x.to(at::kFloat)-y.to(at::kFloat)).abs().max().item<float>()<<'\n';
        throw std::runtime_error("pinned V4.1 vision differs: "+name);
      }
      ++checks;
    };
    for(;reference.contains("case"+std::to_string(cases)+".patches");++cases) {
      const auto p="case"+std::to_string(cases)+".";
      auto grid=reference.load(p+"grid",at::kCPU);const auto h=grid[0].item<std::int64_t>(),w=grid[1].item<std::int64_t>();
      auto patches=reference.load(p+"patches",device);auto x=vision.patch_embed(patches);
      exact(x,p+"patch_embed");auto [cos,sin]=vision.positions(h,w);
      exact(cos,p+"cos");exact(sin,p+"sin");
      auto q=x.reshape({-1,config.at("vision_config").at("num_attention_heads").integer(),cos.size(1)*2});
      exact(deepseek_v41_vision_rotary(q,q,cos,sin).first,p+"rotated");
      auto metadata=prepare_vision_attention_metadata({0,static_cast<std::int32_t>(h*w)},device);
      const auto depth=config.at("vision_config").at("num_hidden_layers").integer();
      for(std::int64_t i=0;i<depth;++i) {
        x=vision.block(i,x,metadata,cos,sin);const auto key=p+"blocks."+std::to_string(i);
        if(reference.contains(key))exact(x,key);
      }
      auto encoded=vision.normalize(x);exact(encoded,p+"encoded");
      exact(vision.align(encoded,h,w),p+"aligned");exact(vision.forward(patches,h,w),p+"aligned");
    }
    if(!cases)throw std::runtime_error("empty V4.1 vision fixture");
    std::cout<<"PASS "<<cases<<" images / "<<checks<<" exact V4.1 vision checks\n";
  } catch(const std::exception& error){std::cerr<<error.what()<<'\n';return 1;}
}
