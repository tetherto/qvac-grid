#include "qvac_grid/models/deepseek_v41/deepseek_v41_parameters.h"
#include "qvac_grid/models/deepseek_v41/deepseek_v41_executable_model.h"
#include "qvac_grid/models/deepseek_v4/deepseek_aot_ops.h"
#include "qvac_grid/kernels/package_kernels.h"
#include <cuda_runtime_api.h>
#include <fstream>
#include <iostream>
#include <sstream>
using namespace qvac_grid;
int main(int argc,char** argv) {
  if (argc != 6) return 77;
  try {
    const std::filesystem::path directory(argv[1]);
    std::ifstream file(directory/"config.json"); std::ostringstream text; text << file.rdbuf();
    auto package = std::make_shared<AotKernelPackage>(KernelManifest::from_file(argv[2]),argv[3]);
    PackageKernels kernels(package,0);
    DeepseekAotOps ops(*package,0);
    const auto rank=std::stoll(argv[4]), tp=std::stoll(argv[5]);
    DeepseekV41Parameters parameters(json::parse(text.str()),{rank,tp},at::Device(at::kCUDA,0),&kernels);
    std::cout << "allocated rank=" << rank << " tp=" << tp << std::endl;
    TorchCheckpoint checkpoint(directory);
    parameters.load(checkpoint,ops);
    if (cudaDeviceSynchronize() != cudaSuccess) throw std::runtime_error("CUDA error after loading");
    // The worker's load phase: decoder layers run process_weights_after_loading
    // (Marlin repack) before the memory profile.
    auto layers=DeepseekV41ExecutableModel::make_layers(parameters,json::parse(text.str()),
        kernels,ops,LinearParallelGroup{rank,tp});
    std::cout << "bound decoder layers=" << layers.size() << std::endl;
    std::uint64_t host=0,gpu=0;
    for (const auto& [name,param] : parameters.bindings().parameters) {
      auto& bytes = param->data.is_cuda() ? gpu : host;
      bytes += param->data.nbytes();
      if (param->data.numel() == 0) throw std::runtime_error("empty parameter "+name);
    }
    std::cout << "loaded parameters=" << parameters.bindings().parameters.size()
              << " host_bytes=" << host << " gpu_bytes=" << gpu << '\n';
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
