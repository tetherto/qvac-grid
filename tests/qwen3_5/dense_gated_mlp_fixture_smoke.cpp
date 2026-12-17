#include "qvac_grid/models/qwen3_5/qwen3_5_weight_loader.h"
// DenseGatedMlp against SGLang module outputs, for a GDN-layer MLP (fused
// SiLU + NVFP4 quantization) and an attention-layer MLP (JIT act_and_mul).
//   MODEL MANIFEST FIXTURES PREFILL_PASS DECODE_PASS
#include "qvac_grid/models/qwen3_5/qwen3_5_model.h"
#include "qvac_grid/layers/linear/dense_gated_mlp.h"
#include "upstream_fixture.h"

#include <cuda_runtime.h>

int main(int argc, char** argv) {
  if (argc != 6) {
    std::cerr << "usage: " << argv[0] << " MODEL MANIFEST FIXTURES PREFILL_PASS DECODE_PASS\n";
    return 2;
  }
  try {
    const at::Device device(at::kCUDA, 0);
    cudaSetDevice(0);
    const std::filesystem::path manifest_path(argv[2]);
    auto package = std::make_shared<qvac_grid::AotKernelPackage>(
        qvac_grid::KernelManifest::from_file(manifest_path), manifest_path.parent_path());
    qvac_grid::PackageKernels kernels(package, 0);
    qvac_grid::AutotuneTable tuning(kernels.data("tuning"));
    qvac_grid::TorchCheckpoint checkpoint(argv[1]);
    const auto quantization = qvac_grid::get_quant_config(argv[1], qvac_grid::Qwen3_5Model::packed_modules_mapping());
    const auto config = qvac_grid::Qwen3_5TextConfig::from_model_directory(argv[1]);
    bool all_exact = true;
    // Layer 0 is GatedDeltaNet (fused), layer 3 full attention (not fused).
    for (auto [layer, fused] : {std::pair{0, true}, std::pair{3, false}}) {
      const std::string prefix = "model.language_model.layers." + std::to_string(layer) + ".mlp";
      qvac_grid::ModelWeights weights;
      weights.name_mapper = [](std::string n) { return qvac_grid::qwen3_5_parameter_name(n); };
      qvac_grid::DenseGatedMlp mlp(weights, quantization.get(), prefix, config.hidden_size,
                             config.intermediate_size, fused,
                             kernels, tuning, device);
    qvac_grid::qwen3_5_load_checkpoint(weights, checkpoint);

      const std::string base = "model.layers." + std::to_string(layer);
      for (const auto& pass : {std::string(argv[4]), std::string(argv[5])}) {
        qvac_grid::test::FixturePass fixture(argv[3], pass);
        const at::Tensor input = fixture.get(base + ".post_attention_layernorm.0", device).contiguous();
        const at::Tensor gate_up_want = fixture.get(base + ".mlp.gate_up_proj", device);
        const at::Tensor gate_up = mlp.gate_up(input);
        const std::string tag = " pass" + pass + " M=" + std::to_string(input.size(0));
        all_exact &= qvac_grid::test::report(base + ".gate_up_proj" + tag,
                                       qvac_grid::test::compare(gate_up, gate_up_want));
        // down_proj from the recorded gate_up output.
        const at::Tensor down = mlp.down(gate_up_want.contiguous());
        cudaDeviceSynchronize();
        all_exact &= qvac_grid::test::report(
            base + ".down_proj" + (mlp.fused_silu_fp4() ? " (fused silu+fp4)" : " (act_and_mul)") + tag,
            qvac_grid::test::compare(down, fixture.get(base + ".mlp.down_proj", device)));
      }
    }
    std::cout << "status=" << (all_exact ? "pass" : "diff") << '\n';
    return all_exact ? 0 : 3;
  } catch (const std::exception& error) {
    std::cerr << "dense_gated_mlp_fixture_smoke: FAIL: " << error.what() << '\n';
    return 1;
  }
}
