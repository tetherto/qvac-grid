#include "qvac_grid/observability/gpu_timer_span.h"
#include "qvac_grid/model_executor/piecewise_cuda_graph.h"
#include <c10/cuda/CUDAGuard.h>
#include <cmath>
#include <iostream>

int main(int argc,char** argv) {
  if(argc!=2)throw std::runtime_error("expected manifest");
  const std::filesystem::path manifest(argv[1]);
  qvac_grid::AotKernelPackage package(qvac_grid::KernelManifest::from_file(manifest),manifest.parent_path());
  qvac_grid::GpuTimerKernel timer_kernel(package,0);
  const c10::cuda::CUDAGuard guard(0);
  qvac_grid::PiecewiseCudaGraph first,second;
  auto pool=std::make_shared<qvac_grid::PiecewiseGraphPool>();
  first.set_pool(pool);second.set_pool(pool);
  auto work1=[](const auto& in){return qvac_grid::PiecewiseCudaGraph::Tensors{in[0]*2};};
  auto work2=[](const auto& in){return qvac_grid::PiecewiseCudaGraph::Tensors{in[0]+3};};
  const auto options=at::TensorOptions().device(at::kCUDA).dtype(at::kFloat);
  for(int n:{64,8,3,1}) {
    auto x=at::ones({n,1024},options);auto y=first.run({x},work1);(void)second.run(y,work2);
  }
  for(int i=0;i<200;++i) {
    int rows[]={1,3,8,64};int n=rows[i%4];
    auto input=at::full({n,1024},static_cast<float>(i),options);
    qvac_grid::GpuTimerSpan span(timer_kernel);span.begin();
    auto intermediate=first.run({input},work1);auto output=second.run(intermediate,work2);
    span.end();span.synchronize();
    const auto ms=span.milliseconds();
    if(!std::isfinite(ms)||ms<=0)throw std::runtime_error("invalid globaltimer span at iteration "+std::to_string(i)+": "+std::to_string(ms)+" ms");
    if(!output[0].eq(static_cast<float>(i*2+3)).all().item<bool>())
      throw std::runtime_error("event observation changed graph outputs");
  }
  std::cout<<"200 graph/stream transitions produced positive globaltimer spans and exact outputs\n";
}
