// Decoder extraction regression: target/MTP residual transitions and graph replay.
#include "qvac_grid/models/qwen3_5/qwen3_5_decoder_layer.h"
#include "qvac_grid/models/qwen3_5/qwen3_5_weight_loader.h"
#include "qvac_grid/models/qwen4_exp/qwen_decoder_layer.h"
#include <type_traits>

#include <c10/cuda/CUDAGuard.h>
#include <iostream>

using namespace qvac_grid;
static_assert(std::is_base_of_v<
    Qwen3_5LinearDecoderLayer<QwenTensorParallelGatedDelta, Qwen4ExpLayerExtensionMixin>,
    Qwen4ExpLinearDecoderLayer>);
static_assert(std::is_base_of_v<
    Qwen3_5AttentionDecoderLayer<QwenTensorParallelQsaAttention, Qwen4ExpLayerExtensionMixin>,
    Qwen4ExpAttentionDecoderLayer>);
int main(int argc, char** argv) {
  if (argc != 3) return 2;
  try {
    // The extension specialization must retain ownership through base deletion.
    struct Extension { virtual ~Extension() = default; };
    struct Attention {
      int* destroyed;
      ~Attention() { ++*destroyed; }
    };
    int destroyed = 0;
    {
      auto attention = std::make_unique<Attention>(&destroyed);
      auto* instance = attention.get();
      auto layer = std::make_unique<Qwen3_5LinearDecoderLayer<Attention, Extension>>(
          std::move(attention));
      if (layer->linear_attn.get() != instance)
        throw std::runtime_error("decoder changed attention instance");
      std::unique_ptr<Extension> extension = std::move(layer);
    }
    if (destroyed != 1) throw std::runtime_error("decoder attention lifetime differs");
    bool rejected = false;
    try {
      Qwen3_5AttentionDecoderLayer<Attention, Extension> invalid(
          std::unique_ptr<Attention>{});
    } catch (const std::invalid_argument&) { rejected = true; }
    if (!rejected) throw std::runtime_error("decoder accepted missing attention");
    const at::Device device(at::kCUDA, 0);
    const c10::cuda::CUDAGuard guard(device);
    const auto config = Qwen3_5TextConfig::from_model_directory(argv[1]);
    if (config.mtp_num_hidden_layers != 1) {
      std::cout << "SKIP: checkpoint needs one MTP layer\n";
      return 77;
    }
    const std::filesystem::path manifest(argv[2]);
    auto package = std::make_shared<AotKernelPackage>(
        KernelManifest::from_file(manifest), manifest.parent_path());
    PackageKernels kernels(package, 0);
    AutotuneTable tuning(kernels.data("tuning"));
    TorchCheckpoint checkpoint(argv[1]);
    auto rope = get_rope({.head_size = config.head_dim,
        .rotary_dim = config.head_dim, .max_position = config.max_position_embeddings,
        .base = config.rope_theta, .rope_scaling = config.rope_scaling,
        .partial_rotary_factor = config.partial_rotary_factor, .device = device});
    ModelWeights weights;
    weights.name_mapper = [](std::string n) { return qwen3_5_parameter_name(n, true); };
    Qwen3_5AttentionDecoderLayer<> layer(weights, nullptr, "mtp.layers.0", config,
                                      rope, kernels, tuning, device);
    qwen3_5_load_checkpoint(weights, checkpoint, true);
    // Independent pre-extraction MTP norm/MLP construction.
    ModelWeights reference_weights;
    reference_weights.name_mapper = weights.name_mapper;
    GemmaRmsNorm input_norm(checkpoint, "mtp.layers.0.input_layernorm.weight",
                            config.rms_norm_eps, kernels, device);
    GemmaRmsNorm post_norm(checkpoint, "mtp.layers.0.post_attention_layernorm.weight",
                           config.rms_norm_eps, kernels, device);
    DenseGatedMlp mlp(reference_weights, nullptr, "mtp.layers.0.mlp",
        config.hidden_size, config.intermediate_size, false, kernels, tuning, device);
    qwen3_5_load_checkpoint(reference_weights, checkpoint, true);
    int cases = 0;
    for (std::int64_t rows : {1, 4, 8, 33}) {
      for (bool has_residual : {false, true}) {
        for (bool graph : {false, true}) {
          // Two inputs per shape ensure replay reads new values and residuals.
          for (int repeat = 0; repeat < 2; ++repeat) {
            auto input = at::randn({rows, config.hidden_size},
                at::TensorOptions().device(device).dtype(at::kBFloat16));
            auto h = input.clone(), expected = input.clone();
            auto r = has_residual ? at::randn_like(input) : at::Tensor{};
            auto expected_r = r.defined() ? r.clone() : at::Tensor{};
            layer.prepare(h, r, graph);
            if (has_residual) input_norm.forward_residual(expected, expected_r);
            else { expected_r = expected; expected = input_norm.forward(expected); }
            if (!at::equal(h, expected) || !at::equal(r, expected_r))
              throw std::runtime_error("decoder prepare output/residual differs");
            // Stand in for attention with fresh data; finish must preserve
            // the pre-attention residual, including on changed-input replay.
            h = at::randn_like(input); expected = h.clone();
            layer.finish(h, r, graph);
            post_norm.forward_residual(expected, expected_r);
            expected = mlp.forward(expected);
            if (!at::equal(h, expected) || !at::equal(r, expected_r))
              throw std::runtime_error("decoder finish output/residual differs");
            ++cases;
          }
        }
      }
    }
    std::cout << "decoder: " << cases << " exact residual/eager/replay cases\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
