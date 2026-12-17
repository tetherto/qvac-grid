#include "qvac_grid/models/qwen4_exp/qwen_model_config.h"
#include <iostream>
#include <limits>

int main() {
  try {
    int cases = 0;
    for (const auto k : {64, 128, 256}) for (const auto v : {64, 128})
      for (const auto tp : {1, 2, 4}) {
        qvac_grid::QwenModelConfig model;
        model.hidden_size = 384;
        model.linear_num_key_heads = 4;
        model.linear_num_value_heads = 12;
        model.linear_key_head_dim = k;
        model.linear_value_head_dim = v;
        model.linear_conv_kernel_dim = 3;
        model.rms_norm_eps = 1e-5;
        model.output_gate_type = "swish";
        const auto c = model.gated_delta_config();
        c.validate(tp - 1, tp);
        if (c.hidden_size != 384 || c.num_key_heads != 4 || c.num_value_heads != 12 ||
            c.key_dim != k || c.value_dim != v || c.conv_kernel != 3 ||
            c.rms_norm_eps != 1e-5 || c.activation != "swish")
          throw std::runtime_error("GDN configuration lost checkpoint fields");
        ++cases;
        for (int invalid = 0; invalid < 9; ++invalid) {
          auto bad = c;
          auto rank = tp - 1, size = tp;
          switch (invalid) {
            case 0: size = 0; break;
            case 1: rank = tp; break;
            case 2: bad.num_key_heads = 0; break;
            case 3: bad.num_value_heads = 5; break;
            case 4: bad.key_dim = 0; break;
            case 5: bad.conv_kernel = 1; break;
            case 6: bad.rms_norm_eps = std::numeric_limits<double>::quiet_NaN(); break;
            case 7: bad.activation = "unknown"; break;
            case 8: bad.hidden_size = 0; break;
          }
          bool rejected = false;
          try { bad.validate(rank, size); }
          catch (const std::invalid_argument&) { rejected = true; }
          if (!rejected) throw std::runtime_error("invalid GDN configuration accepted");
          ++cases;
        }
      }
    std::cout << "status=pass cases=" << cases << '\n';
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
