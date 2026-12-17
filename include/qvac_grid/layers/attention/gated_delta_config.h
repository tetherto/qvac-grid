#pragma once

#include <cstdint>
#include <cmath>
#include <stdexcept>
#include <string>

namespace qvac_grid {
struct GatedDeltaConfig {
  std::int64_t num_key_heads = 0;
  std::int64_t num_value_heads = 0;
  std::int64_t key_dim = 0;
  std::int64_t value_dim = 0;
  std::int64_t conv_kernel = 4;
  double rms_norm_eps = 1e-6;
  std::string activation = "swish";  // RMSNormGated output gate
  std::int64_t hidden_size = 0;

  void validate(std::int64_t tp_rank, std::int64_t tp_size) const {
    if (tp_size <= 0 || tp_rank < 0 || tp_rank >= tp_size ||
        hidden_size <= 0 || num_key_heads <= 0 || num_value_heads <= 0 ||
        num_value_heads % num_key_heads != 0 || num_key_heads % tp_size != 0 ||
        num_value_heads % tp_size != 0 || key_dim <= 0 || value_dim <= 0 ||
        conv_kernel < 2)
      throw std::invalid_argument("invalid GDN head or convolution configuration for tensor parallelism");
    if (!std::isfinite(rms_norm_eps) || rms_norm_eps <= 0)
      throw std::invalid_argument("GDN RMSNorm epsilon must be finite and positive");
    if (activation != "swish" && activation != "silu" && activation != "sigmoid")
      throw std::invalid_argument("unsupported GDN output gate: " + activation);
  }
};

}  // namespace qvac_grid
