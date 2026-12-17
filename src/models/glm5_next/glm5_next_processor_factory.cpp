#include "qvac_grid/models/glm5_next/glm5_next_processor.h"
#include "qvac_grid/multimodal/image_media.h"
#include "qvac_grid/multimodal/multimodal_processor_factory.h"
#include "qvac_grid/entrypoints/server_args.h"
#include <fstream>

namespace qvac_grid {
namespace {
class Glm5NextProcessorModel final : public MultimodalProcessorModel {
 public:
  Glm5NextProcessorModel(Glm5NextProcessorConfig config,json::Value::Object kwargs,
      at::Device device):processor_(std::move(config),device),kwargs_(std::move(kwargs)) {}
  std::any decode(std::string_view bytes) const override { return decode_image_rgb(bytes); }
  std::vector<MultimodalDataItem> prepare_artifact_batch(
      const std::vector<std::any>& media) const override {
    std::vector<at::Tensor> images;
    for (const auto& value:media) images.push_back(std::any_cast<at::Tensor>(value));
    return processor_.prepare_artifact_batch(images,kwargs_);
  }
  MultimodalProcessorOutput compose(const std::vector<std::uint32_t>& ids,
      std::vector<MultimodalDataItem> items) const override {
    // HF stores merge_size on the processor; per-call patchification options
    // do not replace the GLM position composer configuration.
    return processor_.compose(ids,std::move(items));
  }
 private:
  const Glm5NextImageProcessor processor_;
  const json::Value::Object kwargs_;
};
}

std::string glm5_next_processor_fingerprint(const std::filesystem::path& path,
    const json::Value& process_config,std::string_view backend) {
  std::ifstream input(path/"config.json");
  const auto config=json::parse(std::string(std::istreambuf_iterator<char>(input),{}));
  auto str=[](std::string value){return json::Value(std::move(value));};
  const json::Value empty(json::Value::Object{});
  const auto effective=process_config.is_null()?empty:process_config;
  auto section=[&](std::string_view name) {
    const auto it=effective.object().find(name);
    return it==effective.object().end()?empty:it->second;
  };
  json::Value wrapper(json::Value::Object{
      {"wrapper_class",str("transformers.models.glm5_next.processing_glm5_next.Glm5NextProcessor")},
      {"gpu_image_decode",json::Value(true)}, {"image_processor_backend",str(std::string(backend))},
      {"feature_transport",str("cpu")}, {"image_config",section("image")},
      {"video_config",section("video")}, {"audio_config",section("audio")},
      {"wrapped_processor",json::Value()}});
  json::Value payload(json::Value::Object{
      {"transformers",str("5.19.0")},
      {"processor_class",str("sglang.srt.multimodal.processors.glm4v.Glm4vImageProcessor")},
      {"model_type",config.at("model_type")}, {"architectures",config.at("architectures")},
      {"model_config",config},
      {"model_revision",json::Value()}, {"processor_revision",json::Value()},
      {"disable_fast_image_processor",json::Value(backend=="pil")},
      {"mm_process_config",effective}, {"processor",std::move(wrapper)}, {"extra",empty}});
  return mm_content_digest(canonical_mm_json(payload));
}

std::unique_ptr<MultimodalProcessor> make_glm5_next_processor(const ServerArgs& args) {
  if (!args.speculative_algorithm.empty() && args.speculative_algorithm!="none" &&
      args.speculative_algorithm!="NEXTN" && args.speculative_algorithm!="EAGLE") return nullptr;
  return make_glm5_next_processor_on_device(args,at::Device(at::kCUDA,args.base_gpu_id));
}
std::unique_ptr<MultimodalProcessor> make_glm5_next_processor_on_device(
    const ServerArgs& args,at::Device device) {
  auto config=Glm5NextProcessorConfig::load(args.model_path);
  json::Value::Object kwargs;
  if (!args.mm_process_config.is_null()) {
    const auto& values=args.mm_process_config.object();
    if (auto it=values.find("image");it!=values.end()) kwargs=it->second.object();
  }
  (void)config.with_kwargs(kwargs);
  MultimodalProcessorFactoryConfig factory;
  factory.processing_device=device;
  // Glm4vImageProcessor inherits CPU=2, CUDA=1 and IO=4 from BaseProcessor.
  factory.fingerprint=glm5_next_processor_fingerprint(args.model_path,
      args.mm_process_config,args.image_processor_backend);
  factory.model=[config=std::move(config),kwargs=std::move(kwargs)](const at::Device& resolved) {
    return std::make_shared<const Glm5NextProcessorModel>(config,kwargs,resolved);
  };
  return make_multimodal_processor(args,factory);
}
} // namespace qvac_grid
