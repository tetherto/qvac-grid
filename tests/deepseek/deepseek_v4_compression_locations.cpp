#include "qvac_grid/models/deepseek_v4/deepseek_v4_low_ratio_metadata.h"
#include "qvac_grid/models/deepseek_v41/deepseek_v41_cache_ops.h"
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime_api.h>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string_view>

int main(int argc,char** argv) {
  try {
    using namespace qvac_grid;
    const auto options=at::TensorOptions().dtype(at::kLong);
    // Expected compression-metadata outputs for padded graph rows, completed
    // live groups, and incomplete groups. The FP4 index store accepts slot 0;
    // passing -1 instead writes its payload before the cache allocation.
    const auto lengths=at::tensor({0,1,2,3,4,1,2,3,4},options);
    const auto raw=at::tensor({0,0,0,0,0,256,257,258,259},options);
    const auto ratio1=at::tensor({0,0,0,0,0,256,257,258,259},options);
    const auto ratio2=at::tensor({0,-1,0,-1,0,-1,128,-1,129},options);
    if(!at::equal(low_ratio_compression_locations(1,lengths,raw),ratio1) ||
       !at::equal(low_ratio_compression_locations(2,lengths,raw),ratio2))
      throw std::runtime_error("low-ratio compression padding/boundary mismatch");
    if(argc==2 && std::string_view(argv[1])=="--cuda") {
      const auto* directory=std::getenv("QVAC_GRID_TEST_DEEPSEEK_PACKAGE");
      int devices=0;
      if(!directory || !std::filesystem::exists(std::filesystem::path(directory)/"manifest.json") ||
         cudaGetDeviceCount(&devices)!=cudaSuccess || devices==0)return 77;
      const auto root=std::filesystem::path(directory);
      auto package=std::make_shared<AotKernelPackage>(KernelManifest::from_file(root/"manifest.json"),root);
      PackageKernels kernels(package,0);DeepseekV41CacheOps cache_ops(kernels);
      const auto device=at::Device(at::kCUDA,0);
      // Keep the preceding allocation in the same backing tensor: the old
      // metadata's -1 store deterministically changes this guard by 64 bytes.
      auto backing=at::full({64+2*64*68},173,options.device(device).dtype(at::kByte));
      auto cache=backing.narrow(0,64,2*64*68).view({2,64*68});
      auto causal=at::tensor({1,2,3,4,1},options.device(device));
      auto locations=at::tensor({0,0,0,0,64},options.device(device));
      auto slots=low_ratio_compression_locations(1,causal,locations);
      auto keys=at::ones({5,128},options.device(device).dtype(at::kBFloat16));
      cache_ops.store_index(keys,cache,slots,64);
      if(!backing.narrow(0,0,64).eq(173).all().item<bool>())
        throw std::runtime_error("padded compression wrote before the index cache");
      if(!cache[1].ne(173).any().item<bool>())
        throw std::runtime_error("live compression did not write the index cache");
      backing.fill_(173);
      c10::cuda::getCurrentCUDAStream(0).synchronize();
      c10::cuda::CUDAStreamGuard stream(c10::cuda::getStreamFromPool(false,0));
      at::cuda::CUDAGraph graph;
      graph.capture_begin();
      slots=low_ratio_compression_locations(1,causal,locations);
      cache_ops.store_index(keys,cache,slots,64);
      graph.capture_end();graph.replay();
      if(!backing.narrow(0,0,64).eq(173).all().item<bool>() ||
         !cache[1].ne(173).any().item<bool>())
        throw std::runtime_error("captured compression padding/live write mismatch");
    }
    std::cout<<"pinned low-ratio padding and group-boundary locations match\n";
  } catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';return 1;
  }
}
