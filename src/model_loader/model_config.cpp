#include "qvac_grid/model_loader/model_config.h"

#include "qvac_grid/utils/json.h"

#include <fstream>
#include <stdexcept>
#include <string>

namespace qvac_grid {
namespace {

using Object = json::Value::Object;

const json::Value* optional(const Object& object, std::string_view key) {
  const auto found = object.find(key);
  return found == object.end() || found->second.is_null()
             ? nullptr
             : &found->second;
}

std::string read_file(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  if (!input) throw std::runtime_error("Could not open " + path.string());
  const std::streamsize size = input.tellg();
  if (size < 0) {
    throw std::runtime_error("Could not determine the size of " + path.string());
  }
  std::string result(static_cast<std::size_t>(size), '\0');
  input.seekg(0);
  if (size != 0 && !input.read(result.data(), size)) {
    throw std::runtime_error("Could not read " + path.string());
  }
  return result;
}

}  // namespace

ModelConfig ModelConfig::from_json(std::string_view contents) {
  const json::Value root_value = json::parse(contents);
  const Object& root = root_value.object();
  ModelConfig result;
  result.model_type = root.at("model_type").string();
  if (const auto* values = optional(root, "architectures")) {
    for (const auto& value : values->array()) {
      result.architectures.push_back(value.string());
    }
  }
  const Object* text = &root;
  if (const auto* nested = optional(root, "text_config")) {
    text = &nested->object();
  }
  if (const auto* value = optional(*text, "model_type")) {
    result.text_model_type = value->string();
  }
  if (const auto* value = optional(*text, "dspark_block_size"))
    result.dspark_block_size = value->integer();
  if (const auto* value = optional(root, "language_model_only")) {
    result.language_model_only = value->boolean();
  }
  result.has_image_tokens = optional(root, "image_token_id") != nullptr ||
                            optional(root, "vision_config") != nullptr;
  // The derived context length. Transformers exposes rope_parameters under the
  // rope_scaling name, so either key is read.
  double rope_scaling_factor = 1.0;
  const json::Value* rope = optional(*text, "rope_scaling");
  if (rope == nullptr) rope = optional(*text, "rope_parameters");
  if (rope != nullptr && rope->is_object() && !rope->object().empty()) {
    const Object& scaling = rope->object();
    if (const auto* factor = optional(scaling, "factor")) rope_scaling_factor = factor->number();
    if (optional(scaling, "original_max_position_embeddings") != nullptr)
      rope_scaling_factor = 1.0;
    if (const auto* type = optional(scaling, "rope_type");
        type != nullptr && type->is_string() && type->string() == "llama3")
      rope_scaling_factor = 1.0;
  }
  for (const char* key : {"max_sequence_length", "seq_length", "max_seq_len",
                          "model_max_length", "max_position_embeddings"}) {
    if (const auto* value = optional(*text, key)) {
      result.derived_context_length =
          static_cast<std::int64_t>(rope_scaling_factor * value->number());
      break;
    }
  }
  const auto* quantization = optional(root, "quantization_config");
  if (!quantization) quantization = optional(*text, "quantization_config");
  if (quantization) {
    result.quantization_config = *quantization;
    if (const auto* method = optional(quantization->object(), "quant_method")) {
      result.quant_method = method->string();
    }
  }
  return result;
}

ModelConfig ModelConfig::from_model_directory(
    const std::filesystem::path& model_directory) {
  return from_json(read_file(model_directory / "config.json"));
}

}  // namespace qvac_grid
