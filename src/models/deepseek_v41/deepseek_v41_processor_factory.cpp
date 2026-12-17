#include "qvac_grid/models/deepseek_v41/deepseek_v41_processor.h"
#include "qvac_grid/multimodal/image_media.h"
#include "qvac_grid/entrypoints/server_args.h"
#include "qvac_grid/multimodal/multimodal_processor_factory.h"
#include "qvac_grid/models/deepseek_v41/deepseek_v41_config.h"
#include <fstream>
namespace qvac_grid {
namespace {
class ProcessorModel final:public MultimodalProcessorModel {
 public:
  explicit ProcessorModel(DeepseekV41ImageConfig config):processor_(std::move(config)){}
  std::any decode(std::string_view bytes) const override{return decode_image_rgb(bytes);}
  std::vector<MultimodalDataItem> prepare_artifact_batch(const std::vector<std::any>& media) const override {
    std::vector<at::Tensor> images;for(const auto& image:media)images.push_back(std::any_cast<at::Tensor>(image));
    return processor_.prepare_artifact_batch(images);
  }
  MultimodalProcessorOutput compose(const std::vector<std::uint32_t>& ids,
      std::vector<MultimodalDataItem> items) const override{return processor_.compose(ids,std::move(items));}
 private:DeepseekV41ImageProcessor processor_;
};
}
std::string deepseek_v41_processor_fingerprint(const std::filesystem::path& path,
    const json::Value& process_config,std::string_view backend,bool disable_fast) {
  std::ifstream input(path/"config.json");
  auto config=normalize_deepseek_v41_config(
      json::parse(std::string(std::istreambuf_iterator<char>(input),{})));
  auto string=[](std::string value){return json::Value(std::move(value));};
  const json::Value empty(json::Value::Object{}),effective=process_config.is_null()?empty:process_config;
  auto section=[&](std::string_view key){auto it=effective.object().find(key);return it==effective.object().end()?empty:it->second;};
  json::Value wrapper(json::Value::Object{
      {"wrapper_class",string("transformers.tokenization_utils_tokenizers.TokenizersBackend")},
      {"gpu_image_decode",json::Value(false)},{"image_processor_backend",string(std::string(backend))},
      {"feature_transport",string("cpu")},{"image_config",section("image")},
      {"video_config",section("video")},{"audio_config",section("audio")},
      {"wrapped_processor",json::Value()},{"dsv41_preprocess_backend",string("cpu")}});
  json::Value payload(json::Value::Object{
      {"transformers",string("5.19.0")},
      {"processor_class",string("sglang.srt.multimodal.processors.deepseek_v41.DeepseekV41ImageProcessor")},
      {"model_type",config.at("model_type")},{"architectures",config.at("architectures")},
      {"model_config",config},{"model_revision",json::Value()},{"processor_revision",json::Value()},
      {"disable_fast_image_processor",json::Value(disable_fast)},
      {"mm_process_config",effective},{"processor",std::move(wrapper)},{"extra",empty}});
  return mm_content_digest(canonical_mm_json(payload));
}
std::unique_ptr<MultimodalProcessor> make_deepseek_v41_processor(const ServerArgs& args) {
  // Language-only serving has no processor and rejects image requests.
  std::ifstream input(args.model_path/"config.json");
  if(!input)throw std::invalid_argument("cannot open V4.1 config.json");
  if(deepseek_v41_language_model_only(normalize_deepseek_v41_config(
         json::parse(std::string(std::istreambuf_iterator<char>(input),{}))),args.language_model_only))
    return nullptr;
  auto config=DeepseekV41ImageConfig::load(args.model_path);
  if(args.image_processor_backend!="auto" && args.image_processor_backend!="pil")
    throw std::invalid_argument("V4.1 image processor requires auto or pil backend");
  MultimodalProcessorFactoryConfig factory;
  // The pinned default resolves to CPU/PIL on the qualified deployment. The
  // CPU tensor envelope carries the exact BF16 patch bytes, without a tower copy.
  factory.processing_device=at::Device(at::kCPU);
  // TokenizerManager's finalize_cache_identities (_bind_cache_namespaces)
  // binds the fingerprint to every item, with or without the preprocess cache.
  factory.fingerprint=deepseek_v41_processor_fingerprint(args.model_path,args.mm_process_config,
      args.image_processor_backend,args.disable_fast_image_processor);
  factory.model=[config](const at::Device&){return std::make_shared<const ProcessorModel>(config);};
  return make_multimodal_processor(args,factory);
}
} // namespace qvac_grid
