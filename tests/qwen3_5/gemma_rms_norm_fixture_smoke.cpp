#include "qvac_grid/models/qwen3_5/qwen3_5_weight_loader.h"
// GemmaRmsNorm against SGLang: layer-0 input norm (plain), layer-1 input
// norm and the final norm (fused add).
//   MODEL MANIFEST FIXTURES PASS...
#include "qvac_grid/layers/norm/gemma_rms_norm.h"
#include "upstream_fixture.h"

#include <cuda_runtime.h>

int main(int argc, char** argv) {
  if (argc < 5) {
    std::cerr << "usage: " << argv[0] << " MODEL MANIFEST FIXTURES PASS...\n";
    return 2;
  }
  try {
    const at::Device device(at::kCUDA, 0);
    cudaSetDevice(0);
    const std::filesystem::path manifest_path(argv[2]);
    auto package = std::make_shared<qvac_grid::AotKernelPackage>(
        qvac_grid::KernelManifest::from_file(manifest_path), manifest_path.parent_path());
    qvac_grid::PackageKernels kernels(package, 0);
    qvac_grid::TorchCheckpoint checkpoint(argv[1]);
    qvac_grid::ModelWeights weights;
    weights.name_mapper = [](std::string n) { return qvac_grid::qwen3_5_parameter_name(n); };
    const std::string w = "model.language_model.";
    qvac_grid::GemmaRmsNorm layer0(weights, w + "layers.0.input_layernorm.weight", checkpoint.tensor_info(w + "norm.weight").shape.at(0), 1e-6, kernels, device);
    qvac_grid::GemmaRmsNorm layer1(weights, w + "layers.1.input_layernorm.weight", checkpoint.tensor_info(w + "norm.weight").shape.at(0), 1e-6, kernels, device);
    qvac_grid::GemmaRmsNorm final_norm(weights, w + "norm.weight", checkpoint.tensor_info(w + "norm.weight").shape.at(0), 1e-6, kernels, device);

    qvac_grid::qwen3_5_load_checkpoint(weights, checkpoint);
    bool ok = true;
    for (int i = 4; i < argc; ++i) {
      qvac_grid::test::FixturePass f(argv[3], std::string(argv[i]));
      const std::string tag = " pass" + std::string(argv[i]);
      ok &= qvac_grid::test::report("layer0.input_layernorm" + tag,
                              qvac_grid::test::compare(layer0.forward(f.get("model.embed_tokens", device)),
                                                 f.get("model.layers.0.input_layernorm", device)));
      at::Tensor x = f.get("model.layers.0.mlp.down_proj", device).contiguous();
      at::Tensor residual = f.get("model.layers.0.post_attention_layernorm.1", device).contiguous();
      layer1.forward_residual(x, residual);
      ok &= qvac_grid::test::report("layer1.input_layernorm.normed" + tag,
                              qvac_grid::test::compare(x, f.get("model.layers.1.input_layernorm.0", device)));
      ok &= qvac_grid::test::report("layer1.input_layernorm.residual" + tag,
                              qvac_grid::test::compare(residual, f.get("model.layers.1.input_layernorm.1", device)));
      x = f.get("model.layers.63.mlp.down_proj", device).contiguous();
      residual = f.get("model.layers.63.post_attention_layernorm.1", device).contiguous();
      final_norm.forward_residual(x, residual);
      cudaDeviceSynchronize();
      ok &= qvac_grid::test::report("model.norm" + tag,
                              qvac_grid::test::compare(x, f.get("model.norm.0", device)));
    }
    std::cout << "status=" << (ok ? "pass" : "diff") << '\n';
    return ok ? 0 : 3;
  } catch (const std::exception& error) {
    std::cerr << "gemma_rms_norm_fixture_smoke: FAIL: " << error.what() << '\n';
    return 1;
  }
}
