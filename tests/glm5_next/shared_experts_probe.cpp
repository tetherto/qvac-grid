#include "qvac_grid/models/glm5_next/glm5_next_shared_experts.h"
#include "qvac_grid/models/glm5_next/glm5_next_weight_loader.h"
#include "qvac_grid/kernels/kernel_backend_defaults.h"
#include "qvac_grid/entrypoints/http_json.h"
#include <iostream>

using namespace qvac_grid;
int main(int argc, char** argv) {
  try {
    if (argc != 4) throw std::invalid_argument("config directory, CUDA major and backend required");
    const auto config = Glm5NextConfig::from_model_directory(argv[1]);
    auto quant = get_quant_config(argv[1], glm5_next_packed_modules_mapping(),
                                  &glm5_next_hf_to_native_mapper());
    const auto* fp4 = dynamic_cast<ModelOptFp4Config*>(quant.get());
    if (!fp4) throw std::invalid_argument("ModelOpt FP4 fixture required");
    const auto reason = glm5_next_shared_experts_fusion_disable_reason(config, fp4, std::stoi(argv[2]));
    const auto resolved = resolve_shared_experts_config(
        moe_runner_disables_shared_expert_fusion(argv[3]), [&] { return reason; },
        [&] { return config.integer("n_shared_experts"); });
    std::cout << "{\"reason\":" << (reason ? json::quote_string(*reason) : "null")
              << ",\"count\":" << resolved.num_fused_shared_experts << "}\n";
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
