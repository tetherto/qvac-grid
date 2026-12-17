#pragma once
#include "qvac_grid/kernels/package_kernels.h"
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAEvent.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <stdexcept>

namespace qvac_grid {
// Diagnostic timing uses FlashInfer's globaltimer kernel on every
// host. CUDA events provide completion only: their timestamps are unreliable
// in confidential-computing environments. The sidecar compiles and caches a native cubin before capture.
class GpuTimerKernel final {
 public:
  GpuTimerKernel(const AotKernelPackage& package,int device):device_(device) {
    const auto compiled=compile_flashinfer_module(package,device,"flashinfer_globaltimer");
    const auto& recipe=package.manifest().flashinfer_module("flashinfer_globaltimer");
    kernel_=std::make_unique<TritonCubin>(compiled.path,recipe.entrypoints.at(0),1,0,device,false,false);
  }
  void record(const at::Tensor& value) const {
    auto* pointer=value.data_ptr<std::int64_t>();
    kernel_->launch(1,1,1,{&pointer},c10::cuda::getCurrentCUDAStream(device_).stream());
  }
  int device() const {return device_;}
 private:
  int device_;
  std::unique_ptr<TritonCubin> kernel_;
};
class GpuTimerSpan final {
 public:
  explicit GpuTimerSpan(const GpuTimerKernel& kernel):kernel_(kernel),done_(cudaEventDisableTiming) {
    stamps_=at::empty({2},at::TensorOptions().device(at::Device(at::kCUDA,kernel.device())).dtype(at::kLong));
    host_=at::empty({2},at::TensorOptions().dtype(at::kLong).pinned_memory(true));
  }
  void begin() {
    if(begun_)throw std::logic_error("timer already started");
    const c10::cuda::CUDAGuard guard(kernel_.device());
    kernel_.record(stamps_.slice(0,0,1));begun_=true;
  }
  void end() {
    if(!begun_||ended_)throw std::logic_error("invalid timer end");
    const c10::cuda::CUDAGuard guard(kernel_.device());
    kernel_.record(stamps_.slice(0,1,2));
    host_.copy_(stamps_,true);
    done_.record(c10::cuda::getCurrentCUDAStream(kernel_.device()));ended_=true;
  }
  bool ready() const {return ended_&&done_.query();}
  void synchronize() const {if(!ended_)throw std::logic_error("unfinished timer");done_.synchronize();}
  double milliseconds() const {
    if(!ready())throw std::logic_error("timer is not complete");
    const auto* values=host_.data_ptr<std::int64_t>();
    return static_cast<double>(values[1]-values[0])/1e6;
  }
 private:
  const GpuTimerKernel& kernel_;
  at::Tensor stamps_,host_;
  at::cuda::CUDAEvent done_;
  bool begun_=false,ended_=false;
};
} // namespace qvac_grid
