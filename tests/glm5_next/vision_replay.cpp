#include "qvac_grid/models/glm5_next/glm5_next_vision.h"
#include "qvac_grid/models/glm5_next/glm5_next_weight_loader.h"
#include "qvac_grid/layers/quantization/modelopt_quant.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/kernels/autotune_table.h"
#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/distributed/custom_all_reduce_dispatch.h"
#include <c10/cuda/CUDAGuard.h>
#include <cstdlib>
#include <iostream>

using namespace qvac_grid;
int main() {
  try {
    const auto* model=std::getenv("QVAC_GRID_TEST_GLM5_NEXT_MODEL");
    const auto* manifest=std::getenv("QVAC_GRID_TEST_MARLIN_MANIFEST");
    const auto* fixture_root=std::getenv("QVAC_GRID_TEST_GLM5_NEXT_VISION_FIXTURE");
    const auto* rank_text=std::getenv("QVAC_GRID_TP_RANK");
    const auto* world_text=std::getenv("QVAC_GRID_TP_WORLD_SIZE");
    if(!model || !manifest || !fixture_root || !rank_text || !world_text) {
      std::cout<<"QVAC_GRID_TEST_SKIPPED: GLM checkpoint/package/vision fixture and TP group required\n";return 77;
    }
    const auto rank=std::stoi(rank_text),world=std::stoi(world_text);
    const at::Device device(at::kCUDA,rank);const c10::cuda::CUDAGuard guard(device);
    const auto config=Glm5NextConfig::from_model_directory(model);
    auto package=std::make_shared<AotKernelPackage>(KernelManifest::from_file(manifest),std::filesystem::path(manifest).parent_path());
    PackageKernels kernels(package,rank);AutotuneTable tuning(kernels.data("tuning"));
    auto group=std::make_shared<NcclGroup>(std::vector<int>{rank},"",nullptr,1,config.integer("hidden_size"),false);
    dispatch_custom_allreduce(*group,*package,kernels,collective_group_devices(*group),false,"GLM vision component");
    auto reduce=[group](at::Tensor x){std::vector<at::Tensor> values{x};group->all_reduce_sum(values);return values.front();};
    auto quant=get_quant_config(model,glm5_next_packed_modules_mapping(), &glm5_next_hf_to_native_mapper());ModelWeights weights;
    Glm5NextVisionModel visual(weights,config,quant.get(),device,{rank,world},&kernels,&tuning);
    TorchCheckpoint checkpoint(model);
    glm5_next_load_weights(weights,[&](auto&& visit){
      for(const auto& name:checkpoint.tensor_names())if(name.starts_with("model.visual.") || name.starts_with("visual."))
        visit(name,[&]{return checkpoint.view(name);});
    },config.integer("num_hidden_layers"),false);
    // The production selector: fa3 on SM90, fa4 on SM10x, the backend the
    // fixture was generated with on the same GPU.
    const auto* mm_backend=std::getenv("QVAC_GRID_TEST_MM_ATTENTION_BACKEND");
    visual.prepare_attention(kernels,mm_backend?mm_backend:"");
    TorchCheckpoint fixture(std::filesystem::path(fixture_root)/("rank-"+std::to_string(rank)));
    auto exact=[&](const at::Tensor& actual,const at::Tensor& expected,const std::string& key) {
      if(actual.sizes()!=expected.sizes() || actual.scalar_type()!=expected.scalar_type() ||
          !at::equal(actual.contiguous().view(at::kByte),expected.contiguous().view(at::kByte))) {
        if(actual.sizes()==expected.sizes())std::cerr<<key<<" max_abs="<<(actual.to(at::kFloat)-expected.to(at::kFloat)).abs().max().item<float>()<<'\n';
        throw std::runtime_error("GLM pinned vision component differs: "+key);
      }
    };
    std::size_t cases=0,checks=0;
    for(;fixture.contains("case"+std::to_string(cases)+".pixels");++cases) {
      const auto prefix="case"+std::to_string(cases)+".";
      auto grid=fixture.load(prefix+"grid",at::kCPU).contiguous();Glm5NextVisionModel::Grid grids;
      for(std::int64_t i=0;i<grid.size(0);++i){const auto* row=grid.const_data_ptr<std::int64_t>()+i*3;grids.push_back({row[0],row[1],row[2]});}
      auto pixels=fixture.load(prefix+"pixels",device);auto prepared=visual.prepare(pixels,grids);
      exact(visual.patch_embed(pixels),fixture.load(prefix+"patch_embed",device),prefix+"patch_embed");++checks;
      const auto depth=config.vision_config().at("depth").integer();
      for(std::int64_t i=0;i<depth;++i) {
        auto input=i?fixture.load(prefix+"blocks."+std::to_string(i-1),device):fixture.load(prefix+"patch_embed",device).unsqueeze(1);
        const auto key=prefix+"blocks."+std::to_string(i);
        exact(visual.block(i,input,*prepared,reduce),fixture.load(key,device),key);++checks;
      }
      auto post=visual.post_layernorm(fixture.load(prefix+"blocks."+std::to_string(depth-1),device));
      exact(post,fixture.load(prefix+"post_layernorm",device),prefix+"post_layernorm");++checks;
      auto down=visual.downsample(fixture.load(prefix+"post_layernorm",device));
      exact(down,fixture.load(prefix+"downsample",device).reshape(down.sizes()),prefix+"downsample");++checks;
      auto reference_down=fixture.load(prefix+"downsample",device).reshape(down.sizes());
      exact(visual.merge(reference_down,reduce),fixture.load(prefix+"merger",device),prefix+"merger");++checks;
      exact(visual.forward(*prepared,reduce),fixture.load(prefix+"output",device),prefix+"full");++checks;
    }
    if(!cases)throw std::runtime_error("empty GLM vision fixture");
    group->barrier();std::cout<<"PASS rank "<<rank<<": "<<cases<<" actual GLM image grids, "<<checks<<" exact production component checks\n";
  }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
