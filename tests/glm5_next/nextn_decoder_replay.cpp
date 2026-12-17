#include "qvac_grid/models/glm5_next/glm5_next_nextn.h"
#include "qvac_grid/models/glm5_next/glm5_next_weight_loader.h"
#include <ATen/Context.h>
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdlib>
#include <iostream>
using namespace qvac_grid;
namespace {
void exact(const at::Tensor& x,const at::Tensor& y,const std::string& label) {
  if (x.sizes()!=y.sizes() || x.scalar_type()!=y.scalar_type() ||
      !at::equal(x.contiguous().reshape({-1}).view(at::kByte),y.contiguous().reshape({-1}).view(at::kByte)))
    throw std::runtime_error("NEXTN decoder differs from pinned upstream: "+label+
        " max_abs="+std::to_string(x.numel() ? (x.to(at::kFloat)-y.to(at::kFloat)).abs().max().item<double>() : 0));
}
}
int main() {
  try {
    const auto* manifest=std::getenv("QVAC_GRID_TEST_DSA_MANIFEST");
    const auto* model=std::getenv("QVAC_GRID_TEST_GLM5_NEXT_MODEL");
    const auto* directory=std::getenv("QVAC_GRID_TEST_GLM5_NEXT_NEXTN_DECODER_FIXTURE");
    if (!manifest || !model || !directory) {
      std::cout<<"QVAC_GRID_TEST_SKIPPED: NEXTN decoder fixture, checkpoint and package required\n";return 77;
    }
    const c10::cuda::CUDAGuard guard(0);
    at::globalContext().setAllowTF32CuBLAS(false);
    const at::Device device(at::kCUDA,0);
    auto package=std::make_shared<AotKernelPackage>(KernelManifest::from_file(manifest),std::filesystem::path(manifest).parent_path());
    PackageKernels kernels(package,0);
    const auto config=Glm5NextConfig::from_model_directory(model);
    TorchCheckpoint checkpoint(model);
    int checks=0;
    for (int rank=0;rank<4;++rank) {
      ModelWeights weights;
      Glm5NextNextNBoundary boundary(weights,config,kernels,device,true);
      at::Tensor attention_input,attention_output;
      Glm5NextNextNDecoder decoder(weights,config,kernels,device,rank,4,
          [&](const at::Tensor& x) { attention_input=x;return attention_output.clone(); },
          [](const at::Tensor& x){return x;},[](const at::Tensor& x){return x;});
      glm5_next_load_checkpoint(weights,checkpoint,config.integer("num_hidden_layers"),false,
          config.integer("n_routed_experts"),config.integer("n_shared_experts"),true);
      TorchCheckpoint fixture(std::filesystem::path(directory)/("tp4rank"+std::to_string(rank)));
      for (int rows : {0,1,4,8,16,17,32,33,65,257,512}) {
        const auto get=[&](int variant,const std::string& key) {
          return fixture.load("n"+std::to_string(rows)+".v"+std::to_string(variant)+"."+key,device);
        };
        auto embedding=get(0,"embedding"),previous=get(0,"previous");
        attention_output=get(0,"attention_output");
        std::vector<at::Tensor> observed;
        const auto forward=[&] {
          auto projected=boundary.prepare_inputs(embedding,previous);
          auto initial=projected.clone();
          auto out=decoder.forward(projected);
          auto ffn=out.hidden.clone(),residual=out.residual.clone();
          boundary.normalize_output(out.hidden,out.residual);
          observed={initial,attention_input,ffn,residual,out.hidden,out.residual};
        };
        const auto verify=[&](int variant) {
          int i=0;
          for (const auto* key : {"projected","attention_input","ffn_output","ffn_residual","output","final_residual"}) {
            exact(observed.at(i++),get(variant,key),"rank="+std::to_string(rank)+" rows="+std::to_string(rows)+" "+key);++checks;
          }
        };
        const auto inputs=[&](int variant) {
          embedding.copy_(get(variant,"embedding"));previous.copy_(get(variant,"previous"));
          attention_output.copy_(get(variant,"attention_output"));
        };
        for (int variant : {0,1}) {inputs(variant);forward();verify(variant);}
        if (rows) {
          const c10::cuda::CUDAStreamGuard stream(c10::cuda::getStreamFromPool(false,0));
          C10_CUDA_CHECK(cudaDeviceSynchronize());
          at::cuda::CUDAGraph graph;
          graph.capture_begin(at::cuda::graph_pool_handle(),cudaStreamCaptureModeThreadLocal);
          forward();graph.capture_end();
          for (int variant : {0,1}) {inputs(variant);graph.replay();verify(variant);}
        }
        std::cout<<"PASS NEXTN decoder rank="<<rank<<" rows="<<rows<<'\n';
      }
    }
    std::cout<<"PASS "<<checks<<" exact NEXTN decoder checks (supplied attention output)\n";return 0;
  }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
