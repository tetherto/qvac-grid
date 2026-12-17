#include "qvac_grid/multimodal/multimodal_processor_factory.h"
#include "qvac_grid/multimodal/image_normalization.h"
#include "qvac_grid/entrypoints/server_args.h"
#include <ATen/Functions.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/util/Exception.h>
#include <iostream>

namespace {
using namespace qvac_grid;
MultimodalProcessorOutput compose_one(const std::vector<std::uint32_t>& ids,
    std::vector<MultimodalDataItem> artifacts) {
  MultimodalProcessorOutput out;
  out.input_ids.assign(ids.begin(),ids.end());
  out.mm_items=std::move(artifacts);
  out.mm_items.at(0).offsets={{0,0}};
  out.padded_input_ids=pad_mm_tokens(out.input_ids,out.mm_items);
  return out;
}
class Model final : public MultimodalProcessorModel {
 public:
  explicit Model(at::Device device):device_(device) {}
  std::any decode(std::string_view bytes) const override { return std::string(bytes); }
  std::vector<MultimodalDataItem> prepare_artifact_batch(
      const std::vector<std::any>& media) const override {
    // Enough storage to distinguish a retained allocator block from context
    // setup. Use a nondefault stream to exercise thread-scoped pool routing.
    const c10::cuda::CUDAStreamGuard stream(c10::cuda::getStreamFromPool(false,device_.index()));
    auto temporary=at::ones({32*1024*1024},at::TensorOptions().device(device_).dtype(at::kByte));
    auto value=temporary.narrow(0,0,1).to(at::kFloat).view({1,1,1});
    value=normalization_.rescale_and_normalize(value,true,1.0,true,{0.f},{1.f});
    const auto cpu=value.to(at::kCPU);
    if (std::any_cast<std::string>(media.at(0))=="error")
      throw std::invalid_argument("processor failure");
    MultimodalDataItem item;
    item.feature={"uint8",{1},{std::byte{cpu.item<std::uint8_t>()}}};
    item.resolve_input_identity();
    return {std::move(item)};
  }
  MultimodalProcessorOutput compose(const std::vector<std::uint32_t>& ids,
      std::vector<MultimodalDataItem> artifacts) const override {
    return compose_one(ids,std::move(artifacts));
  }
 private:
  at::Device device_;
  ImageNormalization normalization_;
};
// The CUDA instance asks for more memory than any GPU has; the CPU instance
// answers with feature 2. Decoded "video" stays a string, as decoded video is
// not a host image tensor.
class OomModel final : public MultimodalProcessorModel {
 public:
  explicit OomModel(at::Device device):device_(device) {}
  std::any decode(std::string_view bytes) const override {
    if (bytes=="video") return std::string(bytes);
    return at::ones({1},at::kByte);
  }
  std::vector<MultimodalDataItem> prepare_artifact_batch(
      const std::vector<std::any>&) const override {
    if (device_.is_cuda())
      (void)at::empty({std::int64_t{1}<<45},at::TensorOptions().device(device_).dtype(at::kByte));
    MultimodalDataItem item;
    item.feature={"uint8",{1},{std::byte{2}}};
    item.resolve_input_identity();
    return {std::move(item)};
  }
  MultimodalProcessorOutput compose(const std::vector<std::uint32_t>& ids,
      std::vector<MultimodalDataItem> artifacts) const override {
    return compose_one(ids,std::move(artifacts));
  }
 private:
  at::Device device_;
};
template <class F> bool throws_device_oom(F&& f) {
  try { f(); } catch (const c10::OutOfMemoryError&) { return true; }
  return false;
}
std::int64_t reserved(c10::DeviceIndex device) {
  return c10::cuda::CUDACachingAllocator::getDeviceStats(device).reserved_bytes[0].current;
}
} // namespace
int main() {
  if (!c10::cuda::device_count()) return 77;
  try {
    const at::Device device(at::kCUDA,0);
    const c10::cuda::CUDAGuard guard(device);
    ServerArgs args;
    MultimodalProcessorFactoryConfig config;
    config.processing_device=device;
    config.model=[](const at::Device& d) { return std::make_shared<Model>(d); };
    auto processor=make_multimodal_processor(args,config);
    // Production preprocessing can be the frontend's first ATen CUDA use.
    // Do not prime the allocator before exercising that path.
    const auto cold=processor->process({1},{{"data:image/png;base64,b2s="}});
    if (cold.mm_items.at(0).feature.data[0]!=std::byte{1})
      throw std::runtime_error("cold CUDA preprocessing failed");
    c10::cuda::CUDACachingAllocator::emptyCache();
    const auto before=reserved(device.index());
    for (int i=0;i<3;++i) {
      const auto output=processor->process({1},{{"data:image/png;base64,b2s="}});
      if (output.mm_items.at(0).feature.data[0]!=std::byte{1})
        throw std::runtime_error("CPU feature did not survive CUDA pool release");
      if (reserved(device.index())!=before)
        throw std::runtime_error("CUDA preprocessing pool retained temporary storage");
      bool failed=false;
      try { processor->process({1},{{"data:image/png;base64,ZXJyb3I="}}); }
      catch (const std::invalid_argument&) { failed=true; }
      if (!failed || reserved(device.index())!=before)
        throw std::runtime_error("failed preprocessing did not release its CUDA pool");
    }
    std::cout<<"CPU feature CUDA pool lifetime: pass\n";
    // A device OOM redoes an image batch on the CPU only with the opt-in.
    MultimodalProcessorFactoryConfig retry;
    retry.processing_device=device;
    retry.retry_on_cpu_after_gpu_oom=true;
    retry.model=[](const at::Device& d) { return std::make_shared<OomModel>(d); };
    const auto fallback=make_multimodal_processor(args,retry);
    if (fallback->process({1},{{"data:image/png;base64,b2s="}}).mm_items.at(0).feature.data[0]!=std::byte{2})
      throw std::runtime_error("image batch was not redone on the CPU after a device OOM");
    if (!throws_device_oom([&] { fallback->process({1},{{"data:image/png;base64,dmlkZW8="}}); }))
      throw std::runtime_error("a non-image batch was redone on the CPU");
    retry.retry_on_cpu_after_gpu_oom=false;
    const auto strict=make_multimodal_processor(args,retry);
    if (!throws_device_oom([&] { strict->process({1},{{"data:image/png;base64,b2s="}}); }))
      throw std::runtime_error("a device OOM was retried without the opt-in");
    std::cout<<"CPU retry after device OOM: pass\n";
    return 0;
  } catch (const std::exception& e) { std::cerr<<e.what()<<'\n';return 1; }
}
