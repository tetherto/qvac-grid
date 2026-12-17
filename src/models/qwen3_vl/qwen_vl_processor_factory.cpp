#include "qvac_grid/models/qwen3_vl/qwen_vl_processor.h"
#include "qvac_grid/multimodal/image_media.h"
#include "qvac_grid/entrypoints/server_args.h"
#include "qvac_grid/multimodal/multimodal_processor_factory.h"
#include <fstream>
#include <mutex>
#include <algorithm>
#include "qvac_grid/models/qwen3_vl/qwen_vl_video_processor.h"

namespace qvac_grid {
namespace {
class QwenVLProcessorModel final : public MultimodalProcessorModel {
 public:
  QwenVLProcessorModel(QwenVLProcessorConfig config,json::Value::Object kwargs,at::Device device,
      std::filesystem::path checkpoint,json::Value::Object video_kwargs)
      :processor_(std::move(config),device),kwargs_(std::move(kwargs)),device_(device),
       checkpoint_(std::move(checkpoint)),video_kwargs_(std::move(video_kwargs)) {}
  std::any decode(std::string_view bytes) const override { return decode_image_rgb(bytes); }
  std::any decode_media(const ImageData& media,std::string_view bytes) const override {
    if(media.modality=="image") return decode(bytes);
    if(media.modality!="video") throw std::invalid_argument("unsupported media modality: "+media.modality);
    video_state();
    VideoDecoder decoder(bytes,device_);
    return preprocess_video(decoder,qwen_vl_video_preprocess_options(decoder.metadata(),video_kwargs_));
  }
  std::vector<MultimodalDataItem> prepare_artifact_batch(
      const std::vector<std::any>& media) const override {
    std::vector<at::Tensor> images;
    for(const auto& value:media) if(value.type()==typeid(at::Tensor)) images.push_back(std::any_cast<at::Tensor>(value));
    auto image_items=processor_.prepare_artifact_batch(images,kwargs_);
    std::vector<MultimodalDataItem> result;
    std::size_t image=0;
    auto transport=[](at::Tensor tensor,const char* dtype) {
      tensor=tensor.to(at::kCPU).contiguous();
      MultimodalTensor out;out.dtype=dtype;out.shape=tensor.sizes().vec();
      const auto* bytes=static_cast<const std::byte*>(tensor.const_data_ptr());
      out.data.assign(bytes,bytes+tensor.nbytes());return out;
    };
    for(const auto& value:media) {
      if(value.type()==typeid(at::Tensor)) {result.push_back(std::move(image_items.at(image++)));continue;}
      const auto& state=video_state();const auto& c=state.config;
      const auto output=state.processor.preprocess(std::any_cast<const PreprocessedVideo&>(value),
          [&c](auto t,auto h,auto w) {return qwen_vl_video_smart_resize(t,h,w,c.processor,
              c.min_pixels,c.max_pixels,c.cap_pixels_per_frame,c.max_video_tokens);});
      MultimodalDataItem item;item.modality="video";
      item.feature=transport(output.pixel_values_videos,output.pixel_values_videos.scalar_type()==at::kByte?"uint8":"float32");
      item.model_specific_data.emplace("video_grid_thw",transport(at::tensor(
          std::vector<std::int64_t>(output.video_grid_thw.begin(),output.video_grid_thw.end()),at::kLong).view({1,3}),"int64"));
      item.model_specific_data.emplace("video_timestamps",transport(at::tensor(output.timestamps,at::kDouble),"float64"));
      result.push_back(std::move(item));
    }
    return result;
  }
  void identify_artifact(MultimodalDataItem& item,std::string_view key) const override {
    auto grid=item.model_specific_data.at("image_grid_thw");
    grid.shape={3};
    const std::array<MultimodalTensor,2> inputs{item.feature,std::move(grid)};
    item.resolve_artifact_identity(inputs,key);
  }
  MultimodalProcessorOutput compose(const std::vector<std::uint32_t>& ids,
      std::vector<MultimodalDataItem> artifacts) const override {
    if(std::any_of(artifacts.begin(),artifacts.end(),[](const auto& item) {return item.modality=="video";})) {
      const auto& state=video_state();
      return processor_.compose_video(ids,std::move(artifacts),state.tokenizer,state.video_id);
    }
    return processor_.compose(ids,std::move(artifacts),kwargs_);
  }
  const QwenVLImageProcessor processor_;
  const json::Value::Object kwargs_;
 private:
  struct VideoState {
    QwenVLVideoProcessorConfig config;
    Tokenizer tokenizer;
    VideoProcessor processor;
    std::int64_t video_id;
    VideoState(const std::filesystem::path& path,const json::Value::Object& kwargs,at::Device device)
        :config(QwenVLVideoProcessorConfig::load(path,kwargs)),tokenizer(path),processor(config.processor,device) {
      std::ifstream file(path/"config.json");
      const auto model=json::parse(std::string(std::istreambuf_iterator<char>(file),{}));
      video_id=model.at("video_token_id").integer();
    }
  };
  const VideoState& video_state() const {
    std::call_once(video_once_,[this] {video_=std::make_unique<VideoState>(checkpoint_,video_kwargs_,device_);});
    return *video_;
  }
  at::Device device_;
  std::filesystem::path checkpoint_;
  json::Value::Object video_kwargs_;
  mutable std::once_flag video_once_;
  mutable std::unique_ptr<VideoState> video_;
};
} // namespace
std::unique_ptr<MultimodalProcessor> make_qwen_vl_processor(const ServerArgs& args) {
  std::ifstream input(args.model_path/"config.json");
  const auto config=json::parse(std::string(std::istreambuf_iterator<char>(input),{}));
  // The visual tower is unquantized, independently of language quantization.
  // Language-only checkpoints have no resident encoder.
  if (args.tp_size>2 || (config.object().contains("language_model_only") &&
      config.at("language_model_only").boolean())) return nullptr;
  return make_qwen_vl_processor_on_device(args,at::Device(at::kCUDA,args.base_gpu_id));
}
std::unique_ptr<MultimodalProcessor> make_qwen_vl_processor_on_device(const ServerArgs& args,at::Device processing_device) {
  std::ifstream input(args.model_path/"config.json");
  const auto config_json=json::parse(std::string(std::istreambuf_iterator<char>(input),{}));
  if (!config_json.object().contains("vision_config")) return nullptr;
  json::Value::Object kwargs,video_kwargs;
  if (!args.mm_process_config.is_null()) {
    const auto& config=args.mm_process_config.object();
    if (auto it=config.find("image"); it!=config.end()) kwargs=it->second.object();
    if (auto it=config.find("video"); it!=config.end()) video_kwargs=it->second.object();
  }
  auto config=QwenVLProcessorConfig::load(args.model_path);
  // Validate effective options before starting workers or accepting requests.
  (void)config.with_kwargs(kwargs);
  MultimodalProcessorFactoryConfig factory;
  factory.processing_device=processing_device;
  factory.auto_io_workers=16;
  factory.retry_on_cpu_after_gpu_oom=true;
  factory.fingerprint=qwen_vl_processor_fingerprint(args.model_path,args.mm_process_config,args.image_processor_backend);
  factory.model=[config=std::move(config),kwargs=std::move(kwargs),checkpoint=args.model_path,video_kwargs=std::move(video_kwargs)](const at::Device& device) {
    return std::make_shared<const QwenVLProcessorModel>(config,kwargs,device,checkpoint,video_kwargs);
  };
  return make_multimodal_processor(args,factory);
}
} // namespace qvac_grid
