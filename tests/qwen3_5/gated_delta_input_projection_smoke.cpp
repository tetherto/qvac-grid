#include "qvac_grid/models/qwen3_5/qwen3_5_weight_loader.h"
// BF16 GDN input projections as Qwen3.5 runs them: two linears, in_proj_qkvz
// and in_proj_ba, each bit-exact with F.linear on its own weight. Only Qwen4Exp
// merges the two weights (finalize_fused_in_proj); a merged GEMM rounds BA
// differently. Checked on both sides of the 1024-token dual-stream threshold.
// No Triton/sidecar compile is needed.
#include "qvac_grid/models/qwen3_5/qwen3_5_model.h"
#include "qvac_grid/layers/attention/gated_delta_net.h"
#include "qvac_grid/models/qwen3_5/qwen3_5_config.h"

#include "qvac_grid/layers/attention/gdn_attn_backend.h"
#include "qvac_grid/layers/attention/attention_registry.h"
#include "qvac_grid/model_executor/forward_context.h"
#include <cuda_runtime.h>
#include <iostream>

int main(int argc, char** argv) {
  if (argc != 3 && argc != 4) return 2;
  try {
    const at::Device device(at::kCUDA, 0);
    const auto config = qvac_grid::Qwen3_5TextConfig::from_model_directory(argv[1]);
    const auto quant = qvac_grid::get_quant_config(argv[1], qvac_grid::Qwen3_5Model::packed_modules_mapping());
    const std::string prefix = config.architecture == "Qwen3_5ForCausalLM"
                                  ? "model.layers.0.linear_attn"
                                  : "model.language_model.layers.0.linear_attn";
    const std::vector<std::string> qkvz_names{prefix + ".in_proj_qkv", prefix + ".in_proj_z"};
    const std::vector<std::string> ba_names{prefix + ".in_proj_b", prefix + ".in_proj_a"};
    const auto quantized = [&](const std::string& module) {
      if (!quant) return false;
      const qvac_grid::ReplicatedLinear probe(
          1, 1, qvac_grid::LinearOptions{.bias = false, .params_dtype = at::kFloat});
      return quant->get_quant_method(probe, module)->name() != "UnquantizedLinearMethod";
    };
    if (quantized(prefix + ".in_proj_qkvz") || quantized(prefix + ".in_proj_ba")) {
      std::cout << "QVAC_GRID_TEST_SKIPPED: checkpoint has quantized GDN input projections\n";
      return 0;
    }
    const std::filesystem::path manifest(argv[2]);
    auto package = std::make_shared<qvac_grid::AotKernelPackage>(
        qvac_grid::KernelManifest::from_file(manifest), manifest.parent_path());
    qvac_grid::PackageKernels kernels(package, 0);
    qvac_grid::AutotuneTable tuning(kernels.data("tuning"));
    qvac_grid::TorchCheckpoint checkpoint(argv[1]);
    qvac_grid::ModelWeights weights;
    weights.name_mapper = [](std::string n) { return qvac_grid::qwen3_5_parameter_name(n); };
    const qvac_grid::GatedDeltaConfig gdn{config.linear_num_key_heads,
        config.linear_num_value_heads, config.linear_key_head_dim, config.linear_value_head_dim,
        config.linear_conv_kernel_dim, config.rms_norm_eps,
        config.output_gate_type.value_or("swish"), config.hidden_size};
    qvac_grid::GatedDeltaNet layer(weights, quant.get(), prefix, 0,
                                 gdn, kernels, tuning, device);
    qvac_grid::qwen3_5_load_checkpoint(weights, checkpoint);

    if (argc == 4) {
      qvac_grid::MambaStatePool pool(10, device);
      pool.reserve_gdn_layers(1, config.linear_conv_dim(), config.linear_conv_kernel_dim - 1,
          config.linear_num_value_heads, config.linear_value_head_dim,
          config.linear_key_head_dim, at::kBFloat16, at::kFloat);
      (void)pool.register_gdn_layer(config.linear_conv_dim(), config.linear_conv_kernel_dim - 1,
          config.linear_num_value_heads, config.linear_value_head_dim,
          config.linear_key_head_dim, at::kBFloat16, at::kFloat);
      pool.reserve_speculative(8, 3);
      qvac_grid::HybridLinearAttnBackend backend(
          std::make_unique<qvac_grid::AttentionBackend>(),
          std::make_unique<qvac_grid::GDNAttnBackend>(
              std::make_unique<qvac_grid::GDNKernelDispatcher>(kernels)),
          std::vector<std::int64_t>{1});
      layer.set_layer_id(0);
      const auto conv = pool.gdn_convolution_state(0);
      const auto ssm = pool.gdn_temporal_state(0);
      const auto ic = pool.gdn_intermediate_convolution_windows(0);
      const auto it = pool.gdn_intermediate_temporal(0);
      int cases = 0;
      for (std::int64_t count : {1, 4, 8}) {
        const auto slots = at::arange(1, count + 1, at::TensorOptions().device(device).dtype(at::kInt));
        const auto rows = at::arange(count, slots.options());
        for (int mode = 0; mode < 3; ++mode) {
          auto batch = mode == 0 ? qvac_grid::GatedDeltaBatch::decode_step(slots) :
              mode == 1 ? qvac_grid::GatedDeltaBatch::extend(
                  std::vector<std::int64_t>(count, 7), std::vector<std::int64_t>(count, 1), slots) :
                  qvac_grid::GatedDeltaBatch::target_verify_step(slots, 3, rows);
          const auto tokens = count * (mode == 0 ? 1 : mode == 1 ? 7 : 3);
          auto hidden = (at::arange(tokens * config.hidden_size,
              at::TensorOptions().device(device).dtype(at::kFloat)).remainder(17) / 16 - 0.5)
              .to(at::kBFloat16).view({tokens, config.hidden_size});
          conv.fill_(0.125); ssm.fill_(0.0625); ic.zero_(); it.zero_();
          const auto direct = layer.forward_stages(hidden, batch, pool);
          const auto want_conv = conv.clone(), want_ssm = ssm.clone();
          const auto want_ic = ic.clone(), want_it = it.clone();
          conv.fill_(0.125); ssm.fill_(0.0625); ic.zero_(); it.zero_();
          batch.backend = &backend;
          qvac_grid::ForwardContextScope scope(qvac_grid::ForwardContext{backend});
          const auto dispatched = layer.forward_stages(hidden, batch, pool);
          if (!at::equal(direct.core, dispatched.core) ||
              !at::equal(direct.output, dispatched.output) ||
              !at::equal(conv, want_conv) || !at::equal(ssm, want_ssm) ||
              !at::equal(ic, want_ic) || !at::equal(it, want_it))
            throw std::runtime_error("hybrid GDN dispatch changed output or state");
          ++cases;
        }
      }
      std::cout << "backend_cases=" << cases << " exact=true\n";
      return 0;
    }

    const auto weight = [&](const std::vector<std::string>& names) {
      std::vector<at::Tensor> rows;
      for (const auto& name : names)
        rows.push_back(checkpoint.load(name + ".weight", device).to(at::kBFloat16));
      return at::cat(rows, 0).contiguous();
    };
    const at::Tensor qkvz_weight = weight(qkvz_names), ba_weight = weight(ba_names);
    for (std::int64_t tokens : {1, 17, 64, 1024, 1025}) {
      const at::Tensor hidden = (at::arange(tokens * config.hidden_size,
          at::TensorOptions().device(device).dtype(at::kFloat)).remainder(17) / 16 - 0.5)
          .to(at::kBFloat16).view({tokens, config.hidden_size});
      const auto actual = layer.input_projections(hidden, qvac_grid::GatedDeltaBatch{});
      const at::Tensor qkvz = at::linear(hidden, qkvz_weight);
      const at::Tensor ba = at::linear(hidden, ba_weight);
      if (!actual.first.is_contiguous() || !actual.second.is_contiguous())
        throw std::runtime_error("projections are views of a merged GEMM output");
      if (!at::equal(actual.first, qkvz) || !at::equal(actual.second, ba))
        throw std::runtime_error("BF16 GDN projections differ at " + std::to_string(tokens));
      std::cout << "tokens=" << tokens << " exact=true\n";
    }
    std::cout << "status=pass\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "gdn_input_projection: " << error.what() << '\n';
    return 1;
  }
}
