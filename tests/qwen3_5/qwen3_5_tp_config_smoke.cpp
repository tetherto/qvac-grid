#include <iostream>
#include <stdexcept>

#include "qvac_grid/models/qwen3_5/qwen3_5_config.h"

int main() {
  try {
    qvac_grid::Qwen3_5TextConfig config;
    config.full_attention_interval = 4;
    config.num_attention_heads = 24;
    config.num_key_value_heads = 4;
    config.linear_num_key_heads = 16;
    config.linear_num_value_heads = 48;
    config.intermediate_size = 17408;
    for (const auto size : {1, 2, 4, 8}) {
      const auto rank = config.rank_config(size);
      if (rank.num_attention_heads * size != 24 ||
          rank.linear_num_key_heads * size != 16 ||
          rank.linear_num_value_heads * size != 48 ||
          rank.linear_conv_dim() * size != config.linear_conv_dim() ||
          rank.num_key_value_heads != (size > 4 ? 1 : 4 / size))
        throw std::runtime_error("incorrect local head/state dimensions");
    }
    for (const auto size : {0, 3, 6, 16}) {
      bool rejected = false;
      try {
        config.validate_tensor_parallel_size(size);
      } catch (const std::invalid_argument&) {
        rejected = true;
      }
      if (!rejected)
        throw std::runtime_error("invalid TP configuration accepted");
    }
    // Another checkpoint permits non-power-of-two TP, proving the layout
    // comes from its dimensions rather than a whitelist for the test model.
    config.num_key_value_heads = 6;
    config.linear_num_key_heads = 12;
    config.linear_num_value_heads = 24;
    config.intermediate_size = 3072;
    for (const auto size : {3, 6, 12})
      config.validate_tensor_parallel_size(size);
    std::cout << "status=pass\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
