#include "qvac_grid/multimodal/image_normalization.h"
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <iostream>
#include <string_view>

namespace {
at::Tensor reference(at::Tensor images, bool rescale, double factor,
    bool normalize, const std::vector<float>& mean, const std::vector<float>& std) {
  if (normalize) {
    auto m=at::tensor(mean).to(images.device()).view({-1,1,1});
    auto s=at::tensor(std).to(images.device()).view({-1,1,1});
    if (rescale) { m=m*(1.0/factor);s=s*(1.0/factor); }
    images.sub_(m).div_(s);
  } else if (rescale) images.mul_(factor);
  return images;
}
void check(const at::Tensor& actual,const at::Tensor& expected) {
  if (!at::equal(actual,expected)) throw std::runtime_error("normalization differs from uncached operations");
}
} // namespace

int main(int argc,char** argv) {
  try {
    const bool cuda=argc==2 && std::string_view(argv[1])=="--cuda";
    if (cuda && !c10::cuda::device_count()) return 77;
    const at::Device device(cuda?at::Device(at::kCUDA,0):at::Device(at::kCPU));
    qvac_grid::ImageNormalization normalization;
    const auto input=at::arange(3*7*11,at::kFloat).view({1,3,7,11}).to(device);
    // Repeated keys and more than ten distinct configurations exercise hits,
    // eviction, per-request overrides and the two unfused flag combinations.
    for (int round=0;round<2;++round) for (int key=0;key<12;++key) {
      const std::vector<float> mean{.1f+key/100.f,.2f,.3f},std{.5f,.6f,.7f+key/100.f};
      const double factor=1.0/(255+key);
      for (bool rescale:{false,true}) for (bool normalize:{false,true})
        check(normalization.rescale_and_normalize(input.clone(),rescale,factor,normalize,mean,std),
            reference(input.clone(),rescale,factor,normalize,mean,std));
    }
    if (cuda) {
      const auto stream=c10::cuda::getStreamFromPool(false,device.index());
      const std::vector<float> mean{.1f,.2f,.3f},std{.5f,.6f,.7f};
      const double factor=1.0/255;
      const auto expected=reference(input.clone(),true,factor,true,mean,std);
      // Warm on one stream and consume on another, as explicit processor
      // workers can. Cache hits must have no pageable H2D synchronization:
      // those copies are forbidden during CUDA graph capture.
      normalization.rescale_and_normalize(input.clone(),true,factor,true,mean,std);
      const c10::cuda::CUDAStreamGuard guard(stream);
      auto value=input.clone();
      normalization.rescale_and_normalize(value,true,factor,true,mean,std);
      stream.synchronize();
      at::cuda::CUDAGraph graph;
      graph.capture_begin();
      try {
        value.copy_(input);
        normalization.rescale_and_normalize(value,true,factor,true,mean,std);
      } catch (const std::exception& e) {
        std::cerr<<"normalization capture: "<<e.what()<<'\n';
        graph.capture_end();
        throw;
      }
      graph.capture_end();
      graph.replay();stream.synchronize();
      check(value,expected);
    }
    std::cout<<"shared image normalization: pass\n";
    return 0;
  } catch (const std::exception& e) { std::cerr<<e.what()<<'\n';return 1; }
}
