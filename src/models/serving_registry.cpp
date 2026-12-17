// The serving adapter of each architecture: its chat template and its
// reasoning and tool-call parsers. A new family adds its rows here.

#include "qvac_grid/model_executor/serving_model_adapter.h"
#include "qvac_grid/models/deepseek_v41/deepseek_v41_serving_model_adapter.h"

#include "qvac_grid/models/deepseek_v4/deepseek_v4_serving_model_adapter.h"
#include "qvac_grid/models/qwen4_exp/qwen_serving_model_adapter.h"
#include "qvac_grid/models/glm5_next/glm5_next_serving_model_adapter.h"
#include "qvac_grid/models/glm_moe_dsa/glm_moe_dsa_serving_model_adapter.h"
#include "qvac_grid/models/qwen3_vl/qwen_vl_processor_factory.h"
#include "qvac_grid/entrypoints/server_args.h"
#include "qvac_grid/utils/json.h"

#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sstream>
#include <utility>
#include <vector>

namespace qvac_grid {
namespace {

using ServingAdapterFactory = std::unique_ptr<ServingModelAdapter> (*)(
    std::string_view architecture, const std::filesystem::path &model_directory);

std::unique_ptr<ServingModelAdapter>
make_glm_serving_adapter(std::string_view, const std::filesystem::path &) {
  return make_glm5_next_serving_adapter();
}

// Qwen4Exp keeps its vision tower resident on TP when the checkpoint declares
// one (a vision_config, not language_model_only); under attention DP or with
// --language-model-only the checkpoint serves text only.
std::unique_ptr<MultimodalProcessor> make_qwen4_exp_processor(const ServerArgs &args) {
  if (args.language_model_only || args.attn_dp_size > 1 || args.enable_dp_attention) return nullptr;
  std::ifstream input(args.model_path / "config.json");
  if (!input) throw std::runtime_error("cannot read " + (args.model_path / "config.json").string());
  std::stringstream text;
  text << input.rdbuf();
  const json::Value config = json::parse(text.str());
  const auto &fields = config.object();
  const auto vision = fields.find("vision_config");
  const auto language_only = fields.find("language_model_only");
  if (vision == fields.end() || vision->second.is_null() ||
      (language_only != fields.end() && language_only->second.is_boolean() &&
       language_only->second.boolean()))
    return nullptr;
  return make_qwen_vl_processor_on_device(args, at::Device(at::kCUDA, args.base_gpu_id));
}

std::unique_ptr<ServingModelAdapter>
make_glm_moe_dsa_serving(std::string_view, const std::filesystem::path &) {
  return make_glm_moe_dsa_serving_adapter();
}

std::unique_ptr<ServingModelAdapter>
make_qwen_serving_adapter(std::string_view architecture,
                          const std::filesystem::path &) {
  return std::make_unique<detail::QwenServingModelAdapter>(std::string(architecture),
                                                           /*replays_server_warmup=*/false,
                                                           &make_qwen4_exp_processor);
}

// Qwen3.5 serves without reasoning / tool-call parsers unless the flags
// select them.
std::unique_ptr<ServingModelAdapter>
make_qwen3_5_serving_adapter(std::string_view architecture,
                             const std::filesystem::path &) {
  return std::make_unique<detail::QwenServingModelAdapter>(std::string(architecture),
                                                           /*replays_server_warmup=*/true,
                                                           &make_qwen_vl_processor);
}

std::unique_ptr<ServingModelAdapter>
make_deepseek_v4_serving_adapter(std::string_view architecture,
                                 const std::filesystem::path &model_directory) {
  return std::make_unique<detail::DeepseekV4ServingModelAdapter>(
      std::string(architecture), model_directory);
}

std::unique_ptr<ServingModelAdapter>
make_deepseek_v41_serving_adapter(std::string_view,
                                  const std::filesystem::path& model) {
  return std::make_unique<detail::DeepseekV41ServingModelAdapter>(model);
}

// One row per architecture with a model-specific chat/tool/reasoning format.
const std::vector<std::pair<std::string_view, ServingAdapterFactory>> &
serving_adapter_table() {
  static const std::vector<std::pair<std::string_view, ServingAdapterFactory>>
      table{
          {"Glm5NextForConditionalGeneration", &make_glm_serving_adapter},
          {"GlmMoeDsaForCausalLM", &make_glm_moe_dsa_serving},
          {"Qwen4ExpForConditionalGeneration", &make_qwen_serving_adapter},
          {"DeepseekV41ForCausalLM", &make_deepseek_v41_serving_adapter},
          {"DeepseekV4ForCausalLM", &make_deepseek_v4_serving_adapter},
          {"DeepseekV4ForCausalLMDSpark", &make_deepseek_v4_serving_adapter},
          {"Qwen3_5ForConditionalGeneration", &make_qwen3_5_serving_adapter},
          {"Qwen3_5ForCausalLM", &make_qwen3_5_serving_adapter},
      };
  return table;
}

}  // namespace

std::unique_ptr<ServingModelAdapter>
make_serving_model_adapter(std::string_view architecture,
                           const std::filesystem::path &model_directory) {
  for (const auto &[name, factory] : serving_adapter_table()) {
    if (name == architecture) {
      auto adapter = factory(architecture, model_directory);
      if (!model_directory.empty()) adapter->configure_chat_template(model_directory);
      return adapter;
    }
  }
  throw std::runtime_error(
      "no serving adapter is packaged for architecture: " +
      std::string(architecture));
}

}  // namespace qvac_grid
