#include "qvac_grid/layers/attention/triton_paged_attention.h"
#include "qvac_grid/model_executor/multi_device_cuda_graph.h"
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <climits>
#include <iostream>

int main(int argc,char** argv) {
  if(argc!=2)return 2;
  try {
    const std::filesystem::path manifest(argv[1]);
    qvac_grid::AotKernelPackage package(qvac_grid::KernelManifest::from_file(manifest),manifest.parent_path());
    qvac_grid::PackageKernels kernels(std::make_shared<qvac_grid::AotKernelPackage>(
        qvac_grid::KernelManifest::from_file(manifest),manifest.parent_path()),0);
    const auto& geometry=kernels.data("tuning").at("triton_attention").object();
    if(geometry.empty())throw std::runtime_error("missing attention geometry");
    const std::int64_t dim=std::stoll(geometry.begin()->first);
    // The row index still fits int32; its element offset deliberately does not.
    const std::int64_t high=static_cast<std::int64_t>(INT_MAX)/dim+1;
    std::size_t free=0,total=0;
    const c10::cuda::CUDAGuard guard(0);
    C10_CUDA_CHECK(cudaMemGetInfo(&free,&total));
    if(free<static_cast<std::size_t>(2*(high+1)*dim)+(1ULL<<30)) {
      std::cout<<"QVAC_GRID_TEST_SKIPPED: large-address regression needs two FP8 caches beyond INT_MAX element offsets\n";
      return 0;
    }
    const auto options=at::TensorOptions().device(at::kCUDA,0);
    auto kc=at::empty({high+1,1,dim},options.dtype(at::kFloat8_e4m3fn));
    auto vc=at::empty_like(kc);
    for(auto row:{std::int64_t{0},high}) {
      kc[row].zero_();vc[row].fill_(row?3:1);
    }
    auto q=at::zeros({1,2,dim},options.dtype(at::kBFloat16));
    auto out=at::empty_like(q);
    auto indices=at::tensor(std::vector<std::int64_t>{0,high},at::kLong).to(at::Device(at::kCUDA,0));
    auto qo_host=at::tensor(std::vector<std::int32_t>{0,1},at::kInt);
    auto kv_host=at::tensor(std::vector<std::int32_t>{0,2},at::kInt);
    auto qo=qo_host.to(at::Device(at::kCUDA,0)),kv=kv_host.to(at::Device(at::kCUDA,0));
    qvac_grid::TritonPagedAttention attention(kernels,2,1,dim);
    attention.plan(qo_host,kv_host,true);
    auto forward=[&] {attention.run(q,q,q,kc,vc,qo,kv,indices,out,1.,1.,1.);return out;};
    qvac_grid::MultiDeviceCudaGraph graph({0});graph.capture(forward,true);
    for(int value:{1,2,3,2}) {
      const std::vector<std::int64_t> rows=value==1?std::vector<std::int64_t>{0,0}:
          value==3?std::vector<std::int64_t>{high,high}:std::vector<std::int64_t>{0,high};
      indices.copy_(at::tensor(rows,at::kLong));graph.replay();graph.synchronize();
      if(!out.eq(value).all().item<bool>())throw std::runtime_error("large KV address graph replay differs");
    }
    bool rejected=false;
    try {attention.run(q,q,q,kc,vc,qo,kv,indices.to(at::kInt),out,1.,1.,1.);}
    catch(const std::invalid_argument& e) {rejected=std::string(e.what()).find("int64")!=std::string::npos;}
    if(!rejected)throw std::runtime_error("unsafe int32 KV indices were accepted");
    std::cout<<"status=pass: exact graph replay beyond INT_MAX KV element offsets\n";
    return 0;
  }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
