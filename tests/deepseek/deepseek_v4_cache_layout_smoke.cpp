#include "qvac_grid/models/deepseek_v4/deepseek_v4_cache_layout.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_model_config.h"

#include <iostream>
#include <stdexcept>

int main(int argc, char** argv) {
  try {
    if (argc != 2) {
      std::cerr << "usage: " << argv[0] << " MODEL_DIRECTORY\n";
      return 2;
    }
    const auto config =
        qvac_grid::DeepseekV4ModelConfig::from_model_directory(argv[1]);
    const auto layout =
        qvac_grid::DeepseekV4CacheLayout::from_config(config, 6);
    if (layout.target_layers.size() !=
            static_cast<std::size_t>(config.num_hidden_layers) ||
        layout.kv_bytes_per_token != 584 ||
        layout.kv_bytes_per_page_padded != 149760 ||
        layout.index_bytes_per_token != 132 || layout.c4_page_size != 64 ||
        layout.c128_page_size != 2 || layout.c4_state_ring_size != 16 ||
        layout.c128_state_ring_size != 256 || layout.swa_ring_size != 133 ||
        layout.dspark_compression_ratios.size() !=
            static_cast<std::size_t>(config.num_hash_layers)) {
      throw std::runtime_error("DeepSeek V4 cache ABI mismatch");
    }
    // Kernel-ABI accessors consumed by attention, the AOT ops, and the
    // worker: 584-byte packed tokens, 576-byte page padding, 64-token
    // indexer pages of 132-byte rows.
    const auto& packaged = qvac_grid::DeepseekV4CacheLayout::packaged_defaults();
    if (layout.kv_token_bytes() != 584 ||
        layout.kv_page_bytes_padded(256) != 149760 ||
        layout.kv_page_bytes_padded(layout.c4_page_size) != 37440 ||
        layout.kv_page_bytes_padded(layout.c128_page_size) != 1728 ||
        layout.index_row_bytes() != 132 || layout.index_page_tokens() != 64 ||
        layout.index_page_bytes() != 64 * 132 ||
        qvac_grid::DeepseekV4CacheLayout::padded_page_bytes(584, 256) != 149760 ||
        packaged.page_size != layout.page_size ||
        packaged.kv_token_bytes() != layout.kv_token_bytes() ||
        packaged.kv_bytes_per_page_padded != layout.kv_bytes_per_page_padded ||
        packaged.index_row_bytes() != layout.index_row_bytes() ||
        packaged.index_page_bytes() != layout.index_page_bytes() ||
        packaged.c4_page_size != layout.c4_page_size ||
        packaged.c128_page_size != layout.c128_page_size) {
      throw std::runtime_error("DeepSeek V4 cache layout accessor mismatch");
    }
    std::cout << "component=deepseek_v4_cache_layout\n"
              << "full_layers=" << layout.full_layer_count << "\n"
              << "c4_layers=" << layout.c4_layer_count << "\n"
              << "c128_layers=" << layout.c128_layer_count << "\n"
              << "kv_bytes_per_token=" << layout.kv_bytes_per_token << "\n"
              << "kv_bytes_per_page_padded="
              << layout.kv_bytes_per_page_padded << "\n"
              << "index_bytes_per_token=" << layout.index_bytes_per_token
              << "\n"
              << "swa_ring_size=" << layout.swa_ring_size << "\n"
              << "index_page_bytes=" << layout.index_page_bytes() << "\n"
              << "c4_page_bytes_padded="
              << layout.kv_page_bytes_padded(layout.c4_page_size) << "\n"
              << "c128_page_bytes_padded="
              << layout.kv_page_bytes_padded(layout.c128_page_size) << "\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "deepseek_v4_cache_layout_smoke: FAIL: " << error.what()
              << '\n';
    return 1;
  }
}
