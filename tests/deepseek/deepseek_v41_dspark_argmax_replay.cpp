#include "qvac_grid/speculative/row_argmax.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"
#include "qvac_grid/sampling/argmax.h"
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <iostream>
#include <fstream>
#include <sstream>
#include "qvac_grid/utils/json.h"
using namespace qvac_grid;
int main(int argc,char** argv) {
  if(argc!=4)return 77;
  try {
    auto pkg=std::make_shared<AotKernelPackage>(KernelManifest::from_file(argv[2]),argv[3]);
    PackageKernels kernels(pkg,0);TorchCheckpoint fixture(argv[1]);
    // The pinned DSpark accept resolves greedy predictions with sampling.argmax.
    if(!has_sampling_argmax(kernels))throw std::runtime_error("package lacks sampling.argmax");
    c10::cuda::CUDAStreamGuard guard(c10::cuda::getStreamFromPool());
    int checks=0;
    std::ifstream file(std::filesystem::path(argv[1])/"cases.json");std::ostringstream text;text<<file.rdbuf();
    const auto cases=json::parse(text.str());
    for(const auto& c:cases.array()) {
      const auto key=c.at("name").string()+".";
      const auto cols=c.at("cols").integer(),stride=c.at("stride").integer();
      auto storage=fixture.view(key+"0.x").cuda();
      auto x=storage.slice(1,0,cols*stride,stride);
      auto output=speculative_row_argmax(kernels,x);
      if(!at::equal(output.cpu(),fixture.view(key+"0.expected")))throw std::runtime_error("argmax eager mismatch");
      ++checks;
      at::cuda::CUDAGraph graph;
      graph.capture_begin();output=speculative_row_argmax(kernels,x);graph.capture_end();
      for(int iteration=1;iteration<=3;++iteration) {
        storage.copy_(fixture.view(key+std::to_string(iteration)+".x"));graph.replay();
        if(!at::equal(output.cpu(),fixture.view(key+std::to_string(iteration)+".expected")))throw std::runtime_error("argmax changed-input graph mismatch");
        ++checks;
      }
    }
    std::cout<<checks<<" pinned DSpark sampling.argmax eager/graph comparisons\n";
  }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
