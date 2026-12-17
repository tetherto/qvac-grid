#include "qvac_grid/models/deepseek_v4/deepseek_v4_cache_layout.h"

#include <stdexcept>
#include <string>

namespace qvac_grid {
std::int64_t deepseek_v4_compress_state_ring_size(
    std::int64_t compression_ratio, bool speculative) {
  if (compression_ratio != 4 && compression_ratio != 128)
    throw std::invalid_argument("DeepSeek V4 compression ratio must be 4 or 128");
  if (speculative)
    return compression_ratio == 4 ? 16 : 256;
  return compression_ratio == 4 ? 8 : 128;
}

std::int64_t deepseek_v4_compress_state_write_pad(
    std::int64_t compression_ratio, std::int64_t ring_size) {
  if (compression_ratio != 4 && compression_ratio != 128)
    throw std::invalid_argument("DeepSeek V4 compression ratio must be 4 or 128");
  const std::int64_t window =
      compression_ratio * (compression_ratio == 4 ? 2 : 1);
  return ring_size > window ? ring_size - window + 2 : 0;
}

DeepseekV4CacheLayout DeepseekV4CacheLayout::from_config(
    const DeepseekV4ModelConfig& config,
    std::int64_t speculative_num_draft_tokens, std::int64_t page_size,
    std::int64_t swa_page_size) {
  config.validate();
  if (page_size <= 0 || swa_page_size <= 0 || page_size % swa_page_size != 0)
    throw std::invalid_argument("DeepSeek V4 cache page sizes are invalid");
  if (page_size != 256)
    throw std::invalid_argument(
        "The DeepSeek V4 CUDA backend requires page_size=256");
  if (speculative_num_draft_tokens < 0)
    throw std::invalid_argument("speculative draft-token count is negative");

  DeepseekV4CacheLayout result;
  result.page_size = page_size;
  result.swa_page_size = swa_page_size;
  result.sliding_window = config.sliding_window;
  result.qk_rope_head_dim = config.qk_rope_head_dim;
  result.qk_nope_head_dim = config.head_dim - config.qk_rope_head_dim;
  result.index_head_dim = config.index_head_dim;
  if (result.qk_nope_head_dim != 448 || result.qk_rope_head_dim != 64 ||
      result.index_head_dim != 128) {
    throw std::runtime_error(
        "DeepSeek V4 TP4 AOT cache layout requires 448 NoPE, 64 RoPE, and "
        "128 index dimensions");
  }

  // Per KV token: 448 FP8 NoPE bytes + 64 BF16 RoPE values +
  // seven FP32-block scale bytes represented by the packed accessor + one pad.
  result.kv_bytes_per_token =
      result.qk_nope_head_dim + result.qk_rope_head_dim * 2 +
      result.qk_nope_head_dim / 64 + 1;
  result.kv_bytes_per_page_padded =
      padded_page_bytes(result.kv_bytes_per_token, page_size);
  result.index_bytes_per_token =
      result.index_head_dim + result.index_head_dim / 128 * 4;
  result.c4_page_size = page_size / 4;
  result.c128_page_size = page_size / 128;
  const bool speculative = speculative_num_draft_tokens > 0;
  result.c4_state_ring_size =
      deepseek_v4_compress_state_ring_size(4, speculative);
  result.c128_state_ring_size =
      deepseek_v4_compress_state_ring_size(128, speculative);
  result.swa_ring_size =
      config.sliding_window +
      (speculative ? speculative_num_draft_tokens - 1 : 0);

  result.target_layers.reserve(
      static_cast<std::size_t>(config.num_hidden_layers));
  std::int64_t full = 0;
  std::int64_t c4 = 0;
  std::int64_t c128 = 0;
  for (std::int64_t layer = 0; layer < config.num_hidden_layers; ++layer) {
    const std::int64_t ratio =
        config.compress_ratios.at(static_cast<std::size_t>(layer));
    std::int64_t local_index = 0;
    if (ratio == 0)
      local_index = full++;
    else if (ratio == 4)
      local_index = c4++;
    else if (ratio == 128)
      local_index = c128++;
    else
      throw std::runtime_error("Unsupported DeepSeek V4 compression ratio " +
                               std::to_string(ratio));
    result.target_layers.push_back({ratio, local_index});
  }
  result.full_layer_count = full;
  result.c4_layer_count = c4;
  result.c128_layer_count = c128;
  result.dspark_compression_ratios.assign(
      config.compress_ratios.begin() + config.num_hidden_layers,
      config.compress_ratios.end());
  return result;
}

const DeepseekV4CacheLayout& DeepseekV4CacheLayout::packaged_defaults() {
  static const DeepseekV4CacheLayout layout = [] {
    DeepseekV4CacheLayout result;
    result.page_size = 256;
    result.swa_page_size = 256;
    result.qk_nope_head_dim = 448;
    result.qk_rope_head_dim = 64;
    result.index_head_dim = 128;
    result.kv_bytes_per_token =
        result.qk_nope_head_dim + result.qk_rope_head_dim * 2 +
        result.qk_nope_head_dim / 64 + 1;
    result.kv_bytes_per_page_padded =
        padded_page_bytes(result.kv_bytes_per_token, result.page_size);
    result.index_bytes_per_token =
        result.index_head_dim + result.index_head_dim / 128 * 4;
    result.c4_page_size = result.page_size / 4;
    result.c128_page_size = result.page_size / 128;
    return result;
  }();
  return layout;
}

std::string deepseek_v4_pool_sizes_log(const MemoryPoolConfig& config) {
  return "DSV4 pool sizes: full=" + std::to_string(config.max_total_num_tokens) +
         ", swa=" + std::to_string(config.swa_max_total_num_tokens) +
         ", c4=" + std::to_string(config.c4_max_total_num_tokens) +
         ", c128=" + std::to_string(config.c128_max_total_num_tokens) +
         ", c4_state=" + std::to_string(config.c4_state_pool_size) +
         ", c128_state=" + std::to_string(config.c128_state_pool_size);
}

}  // namespace qvac_grid
