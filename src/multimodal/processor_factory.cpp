#include "qvac_grid/multimodal/multimodal_processor_factory.h"
#include "qvac_grid/multimodal/image_media.h"
#include "qvac_grid/entrypoints/server_args.h"
#include <ATen/Context.h>
#include <ATen/cuda/MemPool.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/util/Exception.h>
#include <algorithm>
#include <iostream>
#include <limits>
#include <syncstream>
#include <thread>
#include <typeinfo>

namespace qvac_grid {
namespace {
// CPU feature transport must not leave preprocessing temporaries in the
// tokenizer's pool.
class CpuFeatureProcessor final : public MultimodalProcessorModel {
 public:
  CpuFeatureProcessor(std::shared_ptr<const MultimodalProcessorModel> model,
      at::Device device,std::shared_ptr<const MultimodalProcessorModel> cpu_model)
      :model_(std::move(model)),cpu_model_(std::move(cpu_model)),device_(device) {}
  std::any decode(std::string_view bytes) const override { return model_->decode(bytes); }
  std::any decode_media(const ImageData& media,std::string_view bytes) const override {
    return model_->decode_media(media,bytes);
  }
  std::vector<MultimodalDataItem> prepare_artifact_batch(
      const std::vector<std::any>& media) const override {
    try {
      return prepare_on_device(media);
    } catch (const c10::OutOfMemoryError&) {
      // Decoded images are host tensors; decoded video may live on the device.
      if (!cpu_model_ || std::any_of(media.begin(),media.end(),
              [](const std::any& value) { return value.type()!=typeid(at::Tensor); }))
        throw;
      std::osyncstream(std::cerr) << "multimodal preprocessing ran out of GPU memory on "
                                  << device_ << "; retrying on CPU\n";
      c10::cuda::CUDACachingAllocator::emptyCache();
      return cpu_model_->prepare_artifact_batch(media);
    }
  }
  MultimodalProcessorOutput compose(const std::vector<std::uint32_t>& ids,
      std::vector<MultimodalDataItem> artifacts) const override {
    return model_->compose(ids,std::move(artifacts));
  }
 private:
  std::vector<MultimodalDataItem> prepare_on_device(const std::vector<std::any>& media) const {
    // torch.cuda.device/use_mem_pool initialize CUDA before entering the pool.
    // The native frontend may not have made any ATen CUDA allocation yet.
    at::globalContext().lazyInitDevice(at::kCUDA);
    const c10::cuda::CUDAGuard guard(device_);
    at::cuda::MemPool pool;
    const auto id=pool.id();
    const auto thread=std::this_thread::get_id();
    c10::cuda::CUDACachingAllocator::beginAllocateToPool(device_.index(),id,
        [thread](cudaStream_t) { return std::this_thread::get_id()==thread; });
    struct Release {
      c10::DeviceIndex device;
      c10::MempoolId_t id;
      ~Release() {
        c10::cuda::CUDACachingAllocator::endAllocateToPool(device,id);
        c10::cuda::CUDACachingAllocator::releasePool(device,id);
      }
    } release{device_.index(),id};
    return model_->prepare_artifact_batch(media);
  }
  std::shared_ptr<const MultimodalProcessorModel> model_, cpu_model_;
  at::Device device_;
};
} // namespace
at::Device resolve_fast_image_processing_device(
    const ServerArgs& args,const MultimodalProcessorFactoryConfig& config) {
  if (args.base_gpu_id<0 || args.base_gpu_id>std::numeric_limits<c10::DeviceIndex>::max())
    throw std::invalid_argument("fast image preprocessing base GPU index is out of range");
  const auto device=config.processing_device.value_or(at::Device(at::kCUDA,args.base_gpu_id));
  if ((!device.is_cpu() && !device.is_cuda()) || (device.is_cuda() && device.index()<0))
    throw std::invalid_argument("fast image preprocessing requires CPU or a resolved CUDA device index");
  return device;
}
MultimodalProcessorOptions resolve_multimodal_processor_options(
    const ServerArgs& args, const MultimodalProcessorFactoryConfig& config) {
  const auto device=resolve_fast_image_processing_device(args,config);
  if (args.mm_processor_worker_num<0 || args.mm_io_worker_num<0)
    throw std::invalid_argument("multimodal worker counts must be non-negative");
  if (args.disable_fast_image_processor || args.image_processor_backend=="pil")
    throw std::invalid_argument("native PIL image processor backend is not available");
  if (!args.mm_feature_transport.empty() && args.mm_feature_transport!="cpu")
    throw std::invalid_argument("native multimodal feature transport supports cpu only");
  MultimodalProcessorOptions options;
  options.processor_workers=args.mm_processor_worker_num ? args.mm_processor_worker_num :
      (device.is_cuda() ? 1 : config.auto_cpu_workers);
  options.io_workers=args.mm_io_worker_num ? args.mm_io_worker_num : config.auto_io_workers;
  if (!options.processor_workers || !options.io_workers)
    throw std::invalid_argument("multimodal automatic worker counts must be positive");
  const auto cache_mb=args.mm_preprocess_cache_size_mb.value_or(0);
  if (cache_mb<0 || static_cast<std::uint64_t>(cache_mb)>std::numeric_limits<std::size_t>::max()/(1024*1024))
    throw std::invalid_argument("invalid multimodal preprocess cache budget");
  options.cache_bytes=static_cast<std::size_t>(cache_mb)*1024*1024;
  options.trust_content_hashes=args.trust_mm_content_hashes;
  options.fingerprint=config.fingerprint;
  if (!args.limit_mm_data_per_request.is_null()) {
    const auto& limits=args.limit_mm_data_per_request.object();
    if (auto it=limits.find("image"); it!=limits.end()) {
      if (it->second.integer()<0) throw std::invalid_argument("image limit must be non-negative");
      options.image_limit=it->second.integer();
    }
    if (auto it=limits.find("video"); it!=limits.end()) {
      if (it->second.integer()<0) throw std::invalid_argument("video limit must be non-negative");
      options.video_limit=it->second.integer();
    }
  }
  MediaPolicy policy;
  policy.allowed_media_domains=args.allowed_media_domains;
  policy.media_url_max_file_size_mb=args.media_url_max_file_size_mb;
  options.load=[policy](std::string_view url) { return load_image_bytes(url,policy); };
  return options;
}
std::unique_ptr<MultimodalProcessor> make_multimodal_processor(
    const ServerArgs& args, const MultimodalProcessorFactoryConfig& config) {
  auto options=resolve_multimodal_processor_options(args,config);
  if (!config.model) throw std::invalid_argument("multimodal factory requires a model-owned processor constructor");
  const auto device=resolve_fast_image_processing_device(args,config);
  auto model=config.model(device);
  if (!model) throw std::invalid_argument("multimodal factory requires a processor model");
  if (device.is_cuda()) {
    std::shared_ptr<const MultimodalProcessorModel> cpu_model;
    if (config.retry_on_cpu_after_gpu_oom) {
      cpu_model=config.model(at::Device(at::kCPU));
      if (!cpu_model) throw std::invalid_argument("multimodal factory requires a CPU processor model for its GPU fallback");
    }
    model=std::make_shared<CpuFeatureProcessor>(std::move(model),device,std::move(cpu_model));
  }
  return std::make_unique<MultimodalProcessor>(std::move(options),std::move(model));
}
} // namespace qvac_grid
