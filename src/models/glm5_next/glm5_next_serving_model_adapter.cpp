#include "qvac_grid/models/glm5_next/glm5_next_serving_model_adapter.h"
#include "qvac_grid/models/glm5_next/glm5_next_processor.h"
#include <stdexcept>

namespace qvac_grid {
namespace {
class Glm5NextServingModelAdapter final : public ServingModelAdapter {
 public:
  std::string_view architecture() const noexcept override { return "Glm5NextForConditionalGeneration"; }
  ImageSpeculativeMode image_speculative_mode(std::string_view algorithm) const noexcept override {
    return algorithm=="NEXTN" || algorithm=="EAGLE"
        ? ImageSpeculativeMode::PrefillOnly : ImageSpeculativeMode::Unsupported;
  }
  bool replays_server_warmup() const noexcept override { return true; }
  ServingWarmupRequest process_server_warmup_request(
      const std::filesystem::path& directory, NativeTokenizerManager& tokenizer,
      bool image_serving) const override {
    if (!image_serving) return {process_warmup_request(directory,tokenizer),{}};
    // The image warmup request: the minimal PNG, then the text.
    // Keep the placeholder unexpanded for the normal shared processor path.
    ChatMessage message;
    message.role="user";
    message.content="<|begin_of_image|><|image|><|end_of_image|>Describe the image.";
    return {tokenizer.encode(render_chat({message},ChatTemplateOptions{})),
        {ImageData{std::string(kServerWarmupImage)}}};
  }
  std::unique_ptr<MultimodalProcessor> create_multimodal_processor(const ServerArgs& args) const override {
    return make_glm5_next_processor(args);
  }
  std::string_view image_placeholder() const noexcept override {
    return "<|begin_of_image|><|image|><|end_of_image|>";
  }
  // GLM chat output is parsed with the GLM formats.
  void validate_parsers(std::string_view reasoning, std::string_view tools) const override {
    if (!reasoning.empty() && reasoning != "glm45")
      throw std::invalid_argument("GLM chat supports --reasoning-parser glm45 (or none), got " +
                                  std::string(reasoning));
    if (!tools.empty() && tools != "glm47" && tools != "glm45" && tools != "glm")
      throw std::invalid_argument("GLM chat supports --tool-call-parser glm47, glm45 or glm (or none), got " +
                                  std::string(tools));
  }
};
}
std::unique_ptr<ServingModelAdapter> make_glm5_next_serving_adapter() {
  return std::make_unique<Glm5NextServingModelAdapter>();
}
}
