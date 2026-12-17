#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/kernels/tvm_ffi_call.h"
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <iostream>

int main(int argc,char** argv) {
  try {
    if(argc!=2)throw std::runtime_error("expected manifest");
    const std::filesystem::path path(argv[1]);
    auto package=std::make_shared<qvac_grid::AotKernelPackage>(qvac_grid::KernelManifest::from_file(path),path.parent_path());
    if(!package->manifest().find_flashinfer_module("sampling")) {
      std::cout<<"QVAC_GRID_TEST_SKIPPED: package lacks sampling recipe\n";return 0;
    }
    const c10::cuda::CUDAGuard guard(0);
    const auto stream=c10::cuda::getStreamFromPool(false,0);
    const c10::cuda::CUDAStreamGuard stream_guard(stream);
    qvac_grid::PackageKernels kernels(package,0);
    auto check=[](cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));};
    check(cudaStreamBeginCapture(stream.stream(),cudaStreamCaptureModeThreadLocal));
    bool rejected=false;
    try { (void)kernels.tvm_function("sampling","top_k_renorm_probs"); }
    catch(const std::runtime_error& e) { rejected=std::string(e.what()).find("cannot be compiled during CUDA")!=std::string::npos; }
    cudaGraph_t empty=nullptr;
    check(cudaStreamEndCapture(stream.stream(),&empty));
    if(empty)check(cudaGraphDestroy(empty));
    if(!rejected)throw std::runtime_error("capture-time compilation was not rejected");
    const auto first=kernels.flashinfer_module("sampling");
    qvac_grid::PackageKernels second(package,0);
    const auto hit=second.flashinfer_module("sampling");
    if(!hit.cached || hit.sha256!=first.sha256 || hit.path!=first.path)
      throw std::runtime_error("second sidecar did not reuse the verified binary");
    const auto options=at::TensorOptions().device(at::kCUDA).dtype(at::kFloat);
    auto probs=at::arange(1,9,at::kFloat).view({1,8}).to(at::kCUDA);
    auto output=at::empty_like(probs);
    auto topk=at::full({1},2,options.dtype(at::kInt));
    auto states=at::zeros({1024*1024},options.dtype(at::kByte));
    auto forward=[&]{
      qvac_grid::tvm_ffi_call(kernels.tvm_function("sampling","top_k_renorm_probs"),
          at::Device(at::kCUDA,0),probs,output,qvac_grid::OwnedTensor{topk},std::int64_t{0},
          /*is_deterministic=*/false,states);
    };
    forward();check(cudaStreamSynchronize(stream.stream()));
    cudaGraph_t graph=nullptr;cudaGraphExec_t executable=nullptr;
    check(cudaStreamBeginCapture(stream.stream(),cudaStreamCaptureModeThreadLocal));
    forward();check(cudaStreamEndCapture(stream.stream(),&graph));
    check(cudaGraphInstantiate(&executable,graph,0));
    for(int shift=0;shift<5;++shift) {
      probs.copy_((at::arange(1,9,at::kFloat)+shift).view({1,8}).to(at::kCUDA));
      states.zero_();check(cudaGraphLaunch(executable,stream.stream()));
      check(cudaStreamSynchronize(stream.stream()));
      auto reference=at::zeros({1,8},at::kFloat);
      reference[0][6]=(7.0f+shift)/(15.0f+2*shift);
      reference[0][7]=(8.0f+shift)/(15.0f+2*shift);
      if(!at::allclose(output.cpu(),reference,1e-6,1e-6))throw std::runtime_error("sampling replay differs from reference");
    }
    check(cudaGraphExecDestroy(executable));check(cudaGraphDestroy(graph));
    std::cout<<"PASS cache_reused=true capture_miss_rejected=true graph_replays=5 binary_sha256="<<first.sha256<<" first_cached="<<first.cached<<'\n';
  } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
