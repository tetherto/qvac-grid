#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "qvac_grid/model_executor/pool_configurator.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_model_config.h"

namespace qvac_grid {

struct DeepseekV4LayerCacheLayout {
  std::int64_t compression_ratio{};
  std::int64_t compressed_layer_index{};
};

// CUDA-free description of DeepSeek-V4's FULL/SWA/compressed cache ABI.  The
// formulas and layer mapping are shared by allocation, AOT selection, and
// tests.
struct DeepseekV4CacheLayout {
  std::int64_t page_size = 256;
  std::int64_t swa_page_size = 256;
  std::int64_t sliding_window{};
  std::int64_t qk_nope_head_dim{};
  std::int64_t qk_rope_head_dim{};
  std::int64_t index_head_dim{};
  std::int64_t kv_bytes_per_token{};
  std::int64_t kv_bytes_per_page_padded{};
  std::int64_t index_bytes_per_token{};
  std::int64_t c4_page_size{};
  std::int64_t c128_page_size{};
  std::int64_t c4_state_ring_size{};
  std::int64_t c128_state_ring_size{};
  std::int64_t swa_ring_size{};
  std::int64_t full_layer_count{};
  std::int64_t c4_layer_count{};
  std::int64_t c128_layer_count{};
  std::vector<DeepseekV4LayerCacheLayout> target_layers;
  std::vector<std::int64_t> dspark_compression_ratios;

  // Packaged kernel ABI constants shared by every paged-cache buffer:
  // FULL/compressed pages are rows of kv_bytes_per_token padded up to a
  // multiple of kKvPageAlignment bytes (the Triton store/dequant kernels
  // stride pages by that padded size), and the indexer cache stores
  // kIndexPageTokens 132-byte rows per page.
  static constexpr std::int64_t kKvPageAlignment = 576;
  static constexpr std::int64_t kIndexPageTokens = 64;

  [[nodiscard]] static constexpr std::int64_t padded_page_bytes(
      std::int64_t token_bytes, std::int64_t page_tokens) noexcept {
    return (token_bytes * page_tokens + kKvPageAlignment - 1) /
           kKvPageAlignment * kKvPageAlignment;
  }
  // Bytes of one packed FULL/SWA/compressed KV token (584 for the packaged
  // 448 NoPE + 64 RoPE layout).
  [[nodiscard]] std::int64_t kv_token_bytes() const noexcept {
    return kv_bytes_per_token;
  }
  // Padded byte stride of a page holding page_tokens packed KV tokens
  // (149760 for 256-token FULL pages; compressed pages use page_size/ratio).
  [[nodiscard]] std::int64_t kv_page_bytes_padded(
      std::int64_t page_tokens) const noexcept {
    return padded_page_bytes(kv_bytes_per_token, page_tokens);
  }
  // Bytes of one indexer row (128 FP8 keys + one FP32 scale = 132).
  [[nodiscard]] std::int64_t index_row_bytes() const noexcept {
    return index_bytes_per_token;
  }
  [[nodiscard]] std::int64_t index_page_tokens() const noexcept {
    return kIndexPageTokens;
  }
  // Byte stride of one indexer page (64 * 132).
  [[nodiscard]] std::int64_t index_page_bytes() const noexcept {
    return kIndexPageTokens * index_bytes_per_token;
  }

  [[nodiscard]] static DeepseekV4CacheLayout
  from_config(const DeepseekV4ModelConfig& config,
              std::int64_t speculative_num_draft_tokens,
              std::int64_t page_size = 256,
              std::int64_t swa_page_size = 256);
  // The layout the packaged TP4/sm90 kernels were instantiated for
  // (page_size 256, 448/64/128 head dims).  Used by paths that run without a
  // pooled cache (single-request prefill workspaces, kernel ABI checks).
  [[nodiscard]] static const DeepseekV4CacheLayout& packaged_defaults();
};

[[nodiscard]] std::int64_t deepseek_v4_compress_state_ring_size(
    std::int64_t compression_ratio, bool speculative);
// The "DSV4 pool sizes: ..." log line of `config`.
[[nodiscard]] std::string deepseek_v4_pool_sizes_log(const MemoryPoolConfig& config);
[[nodiscard]] std::int64_t deepseek_v4_compress_state_write_pad(
    std::int64_t compression_ratio, std::int64_t ring_size);

}  // namespace qvac_grid
