#pragma once

// Qwen chat serving, shared by Qwen4Exp and Qwen3.5: the checkpoint's chat
// template, with no output parsers by default.
// --reasoning-parser and --tool-call-parser select registered parsers explicitly.

#include "qvac_grid/model_executor/serving_model_adapter.h"

#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace qvac_grid {

namespace detail {

class QwenServingModelAdapter final : public ServingModelAdapter {
public:
  explicit QwenServingModelAdapter(
      std::string architecture = "Qwen4ExpForConditionalGeneration",
      bool replays_server_warmup = false,
      std::unique_ptr<MultimodalProcessor> (*processor_factory)(const ServerArgs&) = nullptr)
      : architecture_(std::move(architecture)),
        replays_server_warmup_(replays_server_warmup),processor_factory_(processor_factory) {}
  std::unique_ptr<MultimodalProcessor> create_multimodal_processor(
      const ServerArgs& args) const override {
    return processor_factory_ ? processor_factory_(args) : nullptr;
  }
  std::string_view image_placeholder() const noexcept override {
    return processor_factory_ ? "<|vision_start|><|image_pad|><|vision_end|>" : "";
  }
  std::string_view video_placeholder() const noexcept override {
    return processor_factory_ ? "<|vision_start|><|video_pad|><|vision_end|>" : "";
  }
  ImageSpeculativeMode image_speculative_mode(std::string_view algorithm) const noexcept override {
    return processor_factory_ && (algorithm=="NEXTN" || algorithm=="EAGLE")
        ? ImageSpeculativeMode::PrefillOnly : ImageSpeculativeMode::Unsupported;
  }
  [[nodiscard]] bool replays_server_warmup() const noexcept override {
    return replays_server_warmup_;
  }
  ServingWarmupRequest process_server_warmup_request(
      const std::filesystem::path& model_directory,
      NativeTokenizerManager& tokenizer, bool image_serving) const override {
    if (!image_serving)
      return {process_warmup_request(model_directory, tokenizer), {}};
    ChatMessage message;
    message.role = "user";
    message.content = std::string(image_placeholder()) + "Describe the image.";
    ServingWarmupRequest request;
    request.prompt_token_ids = tokenizer.encode(render_chat({message}, ChatTemplateOptions{}));
    request.image_data.push_back(ImageData{std::string(kServerWarmupImage)});
    return request;
  }
  // Retained legacy prefix hook for text-only/unqualified configurations and
  // frozen prefix tests. Qualified image serving uses the typed hook above.
  std::vector<std::uint32_t>
  process_warmup_request(const std::filesystem::path &model_directory,
                       qvac_grid::NativeTokenizerManager &tokenizer) const override {
    const auto read = [&](const char *name) {
      std::ifstream input(model_directory / name);
      std::stringstream text;
      text << input.rdbuf();
      return qvac_grid::json::parse(text.str());
    };
    const qvac_grid::json::Value config = read("config.json");
    if (config.object().find("vision_config") == config.object().end())
      return tokenizer.encode("The capital city of France is");
    // Qwen2VLImageProcessor smart_resize of the 32x32 warmup image.
    const auto processor = read("preprocessor_config.json");
    const auto &fields = processor.object();
    const std::int64_t patch = fields.at("patch_size").integer();
    const std::int64_t merge = fields.at("merge_size").integer();
    const auto &size = fields.at("size").object();
    const double min_pixels = size.at("shortest_edge").number();
    const double max_pixels = size.at("longest_edge").number();
    const double factor = static_cast<double>(patch * merge);
    double height = 32, width = 32;
    double h_bar = std::max(factor, std::round(height / factor) * factor);
    double w_bar = std::max(factor, std::round(width / factor) * factor);
    if (h_bar * w_bar > max_pixels) {
      const double beta = std::sqrt(height * width / max_pixels);
      h_bar = std::max(factor, std::floor(height / beta / factor) * factor);
      w_bar = std::max(factor, std::floor(width / beta / factor) * factor);
    } else if (h_bar * w_bar < min_pixels) {
      const double beta = std::sqrt(min_pixels / (height * width));
      h_bar = std::ceil(height * beta / factor) * factor;
      w_bar = std::ceil(width * beta / factor) * factor;
    }
    const auto image_tokens = static_cast<std::size_t>(
        (h_bar / static_cast<double>(patch)) * (w_bar / static_cast<double>(patch)) /
        static_cast<double>(merge * merge));
    qvac_grid::ChatMessage message;
    message.role = "user";
    message.content = "<|vision_start|><|image_pad|><|vision_end|>Describe the image.";
    const std::vector<std::uint32_t> ids =
        tokenizer.encode(render_chat({message}, qvac_grid::ChatTemplateOptions{}));
    const std::vector<std::uint32_t> pad = tokenizer.encode("<|image_pad|>");
    if (pad.size() != 1)
      throw std::runtime_error("the tokenizer has no single <|image_pad|> token");
    std::vector<std::uint32_t> expanded;
    for (const auto id : ids) {
      if (id == pad.front())
        expanded.insert(expanded.end(), image_tokens, id);
      else
        expanded.push_back(id);
    }
    return expanded;
  }

  [[nodiscard]] std::string_view architecture() const noexcept override {
    return architecture_;
  }

private:
  std::string architecture_;
  bool replays_server_warmup_ = false;
  std::unique_ptr<MultimodalProcessor> (*processor_factory_)(const ServerArgs&) = nullptr;
};

} // namespace detail

} // namespace qvac_grid
