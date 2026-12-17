// ModelOptFp8Linear against SGLang module outputs: the input of each FP8
// projection is the recorded output of the module before it.
//   MODEL MANIFEST FIXTURES PASS [PASS ...]
#include "qvac_grid/kernels/cute_dsl_runtime.h"
#include "qvac_grid/layers/linear/modelopt_fp8_linear.h"
#include "upstream_fixture.h"

#include <cuda_runtime.h>

#include <iostream>

int main(int argc, char** argv) {
  if (argc < 5) {
    std::cerr << "usage: " << argv[0]
              << " MODEL MANIFEST FIXTURES PASS [PASS ...]\n";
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
    const std::string p = "model.language_model.layers.";
    struct Case {
      std::string name;
      std::vector<std::string> shards;
      std::string input;
      std::string output;
      std::int64_t in_features;
    };
    const std::vector<Case> cases{
        {"layer0.in_proj_qkvz", {p + "0.linear_attn.in_proj_qkv", p + "0.linear_attn.in_proj_z"},
         "model.layers.0.input_layernorm", "model.layers.0.linear_attn.in_proj_qkvz", 0},
        {"layer0.out_proj", {p + "0.linear_attn.out_proj"},
         "model.layers.0.linear_attn.norm", "model.layers.0.linear_attn.out_proj", 0},
        {"layer3.qkv_proj", {p + "3.self_attn.q_proj", p + "3.self_attn.k_proj", p + "3.self_attn.v_proj"},
         "model.layers.3.input_layernorm.0", "model.layers.3.qkv_proj", 0},
        // No o_proj case: the dump records attention's pre-gate output
        // ("model.layers.3.attn") and not o_proj's gated input.
        // gated_full_attention_fixture_smoke checks o_proj on the gated input.
    };
    bool all_exact = true;
    for (const auto& c : cases) {
      qvac_grid::ModelOptFp8Linear linear(checkpoint, c.shards, kernels, tuning, device);
      for (int pass_index = 4; pass_index < argc; ++pass_index) {
        const std::string pass(argv[pass_index]);
        qvac_grid::test::FixturePass fixture(argv[3], pass);
        at::Tensor input = fixture.get(c.input, device)
                               .reshape({-1, linear.in_features()})
                               .contiguous();
        const at::Tensor want = fixture.get(c.output, device);
        const at::Tensor got = linear.forward(input).view(want.sizes());
        cudaDeviceSynchronize();
        all_exact &= qvac_grid::test::report(
            c.name + " pass" + pass + " M=" + std::to_string(input.size(0)),
            qvac_grid::test::compare(got, want));
      }
    }
    std::cout << "status=" << (all_exact ? "pass" : "diff") << '\n';
    return all_exact ? 0 : 3;
  } catch (const std::exception& error) {
    std::cerr << "modelopt_fp8_linear_fixture_smoke: FAIL: " << error.what() << '\n';
    return 1;
  }
}
