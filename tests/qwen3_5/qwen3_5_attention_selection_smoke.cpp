#include "qvac_grid/models/qwen3_5/qwen3_5_config.h"

#include <iostream>
#include <stdexcept>

int main() {
  try {
    qvac_grid::Qwen3_5TextConfig config;
    config.head_dim = 256;
    if (config.full_attention_module(false) != "batch_prefill_bf16_bf16_hd256")
      throw std::runtime_error("BF16 checkpoint selected a non-BF16 KV module");
    if (config.full_attention_module(true) != "batch_prefill_bf16_e4m3_hd256")
      throw std::runtime_error("FP8 KV checkpoint changed its attention module");
    config.head_dim = 128;
    if (config.full_attention_module(false) != "batch_prefill_bf16_bf16_hd128" ||
        config.full_attention_module(true) != "batch_prefill_bf16_e4m3_hd128")
      throw std::runtime_error("attention selection ignored checkpoint head_dim");
    std::cout << "status=pass\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "attention_selection: " << error.what() << '\n';
    return 1;
  }
}
