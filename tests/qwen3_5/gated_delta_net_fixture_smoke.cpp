#include "qvac_grid/layers/attention/gdn_attn_backend.h"
#include "qvac_grid/model_executor/forward_context.h"
#include "qvac_grid/models/qwen3_5/qwen3_5_weight_loader.h"
// GatedDeltaNet (layer 0) against SGLang: 64-token prefill from a cleared
// state slot, then the first decode step on the resulting state.
//   MODEL MANIFEST FIXTURES PREFILL_PASS DECODE_PASS
// The state pool has the package's slot count (serving.json), which its Triton
// kernels are specialized for.
#include "qvac_grid/models/qwen3_5/qwen3_5_model.h"
#include "qvac_grid/layers/attention/gated_delta_net.h"
#include "qvac_grid/models/qwen3_5/qwen3_5_config.h"
#include "upstream_fixture.h"

#include <cuda_runtime.h>

int main(int argc, char** argv) {
  if (argc != 6) {
    std::cerr << "usage: " << argv[0] << " MODEL MANIFEST FIXTURES PREFILL_PASS DECODE_PASS\n";
    return 2;
  }
  try {
    qvac_grid::GDNAttnBackend backend;
    qvac_grid::ForwardContextScope context(qvac_grid::ForwardContext{backend});
    const at::Device device(at::kCUDA, 0);
    cudaSetDevice(0);
    const std::filesystem::path manifest_path(argv[2]);
    auto package = std::make_shared<qvac_grid::AotKernelPackage>(
        qvac_grid::KernelManifest::from_file(manifest_path), manifest_path.parent_path());
    qvac_grid::PackageKernels kernels(package, 0);
    qvac_grid::AutotuneTable tuning(kernels.data("tuning"));
    qvac_grid::TorchCheckpoint checkpoint(argv[1]);
    qvac_grid::ModelWeights weights;
    weights.name_mapper = [](std::string n) { return qvac_grid::qwen3_5_parameter_name(n); };
    const auto quantization = qvac_grid::get_quant_config(argv[1], qvac_grid::Qwen3_5Model::packed_modules_mapping());
    const auto config = qvac_grid::Qwen3_5TextConfig::from_model_directory(argv[1]);
    qvac_grid::GatedDeltaConfig gdn{config.linear_num_key_heads, config.linear_num_value_heads,
                              config.linear_key_head_dim, config.linear_value_head_dim,
                              config.linear_conv_kernel_dim, config.rms_norm_eps,
                              config.output_gate_type.value_or("swish"), config.hidden_size};
    qvac_grid::GatedDeltaNet layer(weights, quantization.get(),
                             "model.language_model.layers.0.linear_attn", 0, gdn, kernels,
                             tuning, device);
    qvac_grid::qwen3_5_load_checkpoint(weights, checkpoint);

    // Any pool size: the Triton kernels specialized on it compile at run time.
    const std::int64_t slots = 8;
    qvac_grid::MambaStatePool pool(slots, device);
    pool.reserve_gdn_layers(1, config.linear_conv_dim(),
                            config.linear_conv_kernel_dim - 1,
                            config.linear_num_value_heads,
                            config.linear_value_head_dim,
                            config.linear_key_head_dim, at::kBFloat16,
                            at::kFloat);
    (void)pool.register_gdn_layer(
        config.linear_conv_dim(), config.linear_conv_kernel_dim - 1,
        config.linear_num_value_heads, config.linear_value_head_dim,
        config.linear_key_head_dim, at::kBFloat16, at::kFloat);
    const at::Tensor slot = at::full({1}, 1, at::TensorOptions().device(device).dtype(at::kInt));
    bool ok = true;
    auto check = [&](const std::string& tag, const qvac_grid::GatedDeltaNet::Stages& s,
                     const qvac_grid::test::FixturePass& f) {
      const std::string p = "model.layers.0.linear_attn.";
      ok &= qvac_grid::test::report(tag + " in_proj_qkvz", qvac_grid::test::compare(s.qkvz, f.get(p + "in_proj_qkvz", device)));
      ok &= qvac_grid::test::report(tag + " in_proj_ba", qvac_grid::test::compare(s.ba, f.get(p + "in_proj_ba", device)));
      // Decode returns (core, z), recorded as attn.0 / attn.1.
      const at::Tensor core_want = f.get(f.has(p + "attn") ? p + "attn" : p + "attn.0", device);
      ok &= qvac_grid::test::report(tag + " core", qvac_grid::test::compare(s.core.reshape(core_want.sizes()), core_want));
      const at::Tensor norm_want = f.get(p + "norm", device);
      ok &= qvac_grid::test::report(tag + " norm", qvac_grid::test::compare(s.normed.reshape(norm_want.sizes()), norm_want));
      ok &= qvac_grid::test::report(tag + " out_proj", qvac_grid::test::compare(s.output, f.get(p + "out_proj", device)));
    };
    qvac_grid::test::FixturePass prefill(argv[3], std::string(argv[4]));
    const at::Tensor hidden = prefill.get("model.layers.0.input_layernorm", device).contiguous();
    const auto extend = qvac_grid::GatedDeltaBatch::extend({hidden.size(0)}, {0}, slot);
    auto stages = layer.forward_stages(hidden, extend, pool);
    cudaDeviceSynchronize();
    check("prefill", stages, prefill);
    qvac_grid::test::FixturePass decode(argv[3], std::string(argv[5]));
    const at::Tensor next = decode.get("model.layers.0.input_layernorm", device).contiguous();
    stages = layer.forward_stages(next, qvac_grid::GatedDeltaBatch::decode_step(slot), pool);
    cudaDeviceSynchronize();
    check("decode", stages, decode);
    std::cout << "status=" << (ok ? "pass" : "diff") << '\n';
    return ok ? 0 : 3;
  } catch (const std::exception& error) {
    std::cerr << "gated_delta_net_fixture_smoke: FAIL: " << error.what() << '\n';
    return 1;
  }
}
