#include "qvac_grid/models/glm5_next/glm5_next_nextn.h"
#include "qvac_grid/entrypoints/http_json.h"
#include <c10/cuda/CUDAGuard.h>
#include <cstdlib>
#include <iostream>

using namespace qvac_grid;

int main() {
  try {
    const auto* manifest = std::getenv("QVAC_GRID_TEST_DSA_MANIFEST");
    const auto* model = std::getenv("QVAC_GRID_TEST_GLM5_NEXT_MODEL");
    const auto* tp_arg = std::getenv("QVAC_GRID_TEST_TP");
    if (!manifest || !model || !tp_arg) {
      std::cout << "QVAC_GRID_TEST_SKIPPED: checkpoint, package and TP size required\n";
      return 77;
    }
    const auto tp = std::stoll(tp_arg);
    const c10::cuda::CUDAGuard guard(0);
    const at::Device device(at::kCUDA, 0);
    auto package = std::make_shared<AotKernelPackage>(KernelManifest::from_file(manifest),
        std::filesystem::path(manifest).parent_path());
    PackageKernels kernels(package, 0);
    const auto original = Glm5NextConfig::from_model_directory(model);
    // The NextN draft model discards modelopt_fp4 for the whole decoder, even
    // when the checkpoint omits its draft exclusions or names them differently
    // (ModelOpt 0.47 exports list only model.layers.N* under "ignore").
    const auto layer = std::to_string(original.integer("num_hidden_layers"));
    for (const auto& excluded : std::vector<json::Value::Array>{
        {}, {json::Value("model.decoder.*")},
        {json::Value("model.language_model.layers." + layer + ".*")},
        {json::Value("model.language_model.layers." + layer + "*"),
         json::Value("model.layers." + layer + "*")}}) {
      auto quant = original.quantization_config().object();
      // ModelOptFp4Config reads ignore, then modules_to_not_convert, then
      // exclude_modules: replace all three.
      quant.erase("modules_to_not_convert");
      quant.erase("exclude_modules");
      quant["ignore"] = json::Value(excluded);
      auto config = Glm5NextConfig::from_json(http_json::serialize_json(json::Value(
          json::Value::Object{{"text_config", original.text_config()},
                             {"quantization_config", json::Value(quant)}})));
      ModelWeights weights;
      Glm5NextNextNMoE moe(weights, config, kernels, device, 0, tp,
          {.target = "marlin", .draft = "marlin", .enable_shared_expert_fusion = false});
      const auto hidden = config.integer("hidden_size");
      const auto intermediate = config.integer("moe_intermediate_size") / tp;
      const auto experts = config.integer("n_routed_experts");
      const auto& w13 = weights.parameters.at("model.decoder.mlp.experts.w13_weight")->data;
      const auto& w2 = weights.parameters.at("model.decoder.mlp.experts.w2_weight")->data;
      if (w13.scalar_type() != at::kBFloat16 || w2.scalar_type() != at::kBFloat16 ||
          w13.sizes() != at::IntArrayRef{experts, 2 * intermediate, hidden} ||
          w2.sizes() != at::IntArrayRef{experts, hidden, intermediate} ||
          moe.num_fused_shared_experts() != 0)
        throw std::runtime_error("NEXTN decoder must retain T's BF16 expert storage");
    }
    std::cout << "PASS NEXTN BF16 construction with absent, native and checkpoint exclusions\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
