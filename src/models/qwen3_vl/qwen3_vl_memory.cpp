#include "qvac_grid/models/qwen3_vl/qwen3_vl_memory.h"
#include "qvac_grid/model_executor/memory_defaults.h"

#include "qvac_grid/utils/json.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"

#include <fstream>
#include <limits>
#include <regex>
#include <sstream>
#include <stdexcept>

namespace qvac_grid {

std::int64_t checkpoint_vision_tower_bytes(
    const std::filesystem::path& model_directory, std::int64_t tp_size) {
  if (tp_size <= 0) throw std::invalid_argument("vision TP size must be positive");
  if (!checkpoint_vision_tower_shape(model_directory)) return 0;
  const auto read_json = [](const std::filesystem::path& path) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("cannot read " + path.string());
    std::ostringstream text;
    text << input.rdbuf();
    return json::parse(text.str());
  };
  const auto config = read_json(model_directory / "config.json");
  const auto& vision = config.object().at("vision_config").object();
  const auto heads = vision.at("num_heads").integer();
  // VisionAttention divides both Q and KV heads (ordinary MHA here).
  if (heads <= 0 || heads % tp_size != 0)
    throw std::runtime_error("Qwen3VL vision num_heads must divide evenly across TP");
  const auto index = read_json(model_directory / "model.safetensors.index.json");
  TorchCheckpoint checkpoint(model_directory);
  // Vision MLP, patch mergers and attention: column/QKV biases shard; row
  // biases, LayerNorm and Conv3d replicate.
  const std::regex column(R"((blocks\.\d+\.(attn\.(qkv|qkv_proj)|mlp\.linear_fc1)|(merger|deepstack_merger_list\.\d+)\.linear_fc1)\.(weight|bias))");
  const std::regex row(R"((blocks\.\d+\.(attn\.proj|mlp\.linear_fc2)|(merger|deepstack_merger_list\.\d+)\.linear_fc2)\.(weight|bias))");
  const std::regex replicated(R"((patch_embed\.proj|blocks\.\d+\.norm[12]|(merger|deepstack_merger_list\.\d+)\.norm)\.(weight|bias))");
  __int128 bytes = 0;
  for (const auto& [name, shard] : index.object().at("weight_map").object()) {
    (void)shard;
    std::string relative;
    if (name.starts_with("visual.")) relative = name.substr(7);
    else if (name.starts_with("model.visual.")) relative = name.substr(13);
    else continue;
    const auto info = checkpoint.tensor_info(name);
    __int128 elements = info.element_count();
    int dimension = -1;
    if (std::regex_match(relative, column)) dimension = 0;
    else if (std::regex_match(relative, row)) {
      if (relative.ends_with(".weight")) dimension = 1;
    } else if (relative == "pos_embed.weight") {
      // VocabParallelEmbedding: pad to 64, multiplying the padding by TP
      // only when the initially padded vocabulary is not TP-divisible.
      if (info.shape.size() != 2)
        throw std::runtime_error("invalid vision position embedding shape");
      std::int64_t padding = 64;
      if (((info.shape[0] + 63) / 64 * 64) % tp_size) padding *= tp_size;
      elements = static_cast<__int128>((info.shape[0] + padding - 1) / padding * padding) *
                 info.shape[1] / tp_size;
    } else if (!std::regex_match(relative, replicated)) {
      throw std::runtime_error("unsupported Qwen3VL vision tensor for memory sizing: " + name);
    }
    if (dimension >= 0) {
      if (info.shape.size() <= static_cast<std::size_t>(dimension) ||
          info.shape[dimension] % tp_size != 0)
        throw std::runtime_error("vision tensor cannot be sharded across TP: " + name);
      elements /= tp_size;
    }
    // Qwen3VL constructs the visual tower with quant_config=None even when
    // the language model is FP8 (including Qwen4Exp).
    bytes += elements * 2;
  }
  if (bytes > std::numeric_limits<std::int64_t>::max())
    throw std::overflow_error("vision tower size exceeds int64 capacity");
  return static_cast<std::int64_t>(bytes);
}

}  // namespace qvac_grid
