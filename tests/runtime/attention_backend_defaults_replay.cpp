#include "qvac_grid/layers/attention/attention_backend_defaults.h"

#include <iostream>

int main() {
  qvac_grid::AttentionBackendDefaultContext c;
  std::string oot, algorithm;
  std::int64_t topk, page;
  while (std::cin >> oot >> c.requires_flashinfer_cross_attention >> c.use_mla_backend
         >> c.is_sail >> c.is_hopper_with_cuda_12_3 >> c.is_sm100 >> c.is_hip
         >> c.is_mps >> c.has_flashinfer >> c.has_attention_sinks >> c.has_asymmetric_kv
         >> c.local_kv_heads >> algorithm >> topk >> page) {
    c.out_of_tree_default = oot == "-" ? std::nullopt : std::make_optional(oot);
    c.speculative_algorithm = algorithm == "-" ? std::nullopt : std::make_optional(algorithm);
    c.speculative_eagle_topk = topk == -1 ? std::nullopt : std::make_optional(topk);
    c.page_size = page == -1 ? std::nullopt : std::make_optional(page);
    std::cout << qvac_grid::get_default_attn_backend(c) << '\n';
  }
  return std::cin.eof() ? 0 : 1;
}
