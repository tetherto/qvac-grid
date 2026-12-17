// Parses a Qwen3.5 checkpoint's text config and ModelOpt quantization and
// prints the per-module linear methods the runtime will build.
#include "qvac_grid/models/qwen3_5/qwen3_5_model.h"
#include "qvac_grid/layers/vocab_parallel_embedding.h"
#include "qvac_grid/models/qwen3_5/qwen3_5_config.h"

#include <iostream>
#include <stdexcept>
#include <string>

namespace {
std::string method(const qvac_grid::QuantizationConfig* config, const std::string& prefix,
                   qvac_grid::LayerKind kind = qvac_grid::LayerKind::Linear) {
  if (kind == qvac_grid::LayerKind::ParallelLMHead) {
    const qvac_grid::ParallelLMHead probe(
        64, 16, qvac_grid::VocabParallelOptions{.params_dtype = at::kFloat,
                                                 .quant_config = config,
                                                 .prefix = prefix});
    return std::string(probe.quant_method().name());
  }
  const qvac_grid::ReplicatedLinear probe(
      1, 1, qvac_grid::LinearOptions{.bias = false, .params_dtype = at::kFloat});
  return std::string(config->get_quant_method(probe, prefix)->name());
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "usage: " << argv[0] << " MODEL_DIRECTORY\n";
    return 2;
  }
  try {
    const auto config = qvac_grid::Qwen3_5TextConfig::from_model_directory(argv[1]);
    std::cout << "architecture=" << config.architecture
              << "\nlayers=" << config.num_hidden_layers
              << " full_attention=" << config.full_attention_layer_ids().size()
              << " linear_attention=" << config.linear_attention_layer_ids().size()
              << "\nhidden=" << config.hidden_size << " intermediate="
              << config.intermediate_size << " vocab=" << config.vocab_size
              << "\nheads=" << config.num_attention_heads << "/"
              << config.num_key_value_heads << " head_dim=" << config.head_dim
              << " rotary_dim=" << config.rotary_dim()
              << " theta=" << config.rope_theta
              << " is_mrope_enabled=" << config.is_mrope_enabled
              << " mrope_interleaved=" << config.mrope_interleaved
              << "\ngdn k/v heads=" << config.linear_num_key_heads << "/"
              << config.linear_num_value_heads << " conv_dim=" << config.linear_conv_dim()
              << " ssm_dtype=" << config.mamba_ssm_dtype
              << "\nattn_output_gate=" << config.attn_output_gate
              << " tie_word_embeddings=" << config.tie_word_embeddings
              << " eos=";
    for (auto id : config.eos_token_ids) std::cout << id << ",";
    // The token budget prices the MTP draft's own KV layers. Upstream
    // (spec_aux_hidden_state.py) prices num_nextn_predict_layers without a
    // draft path, none for a Qwen3.5 config.
    const auto priced = config.eagle_draft_kv_layers();
    std::cout << "\nmtp_layers=" << config.mtp_num_hidden_layers
              << " priced_draft_kv_layers=" << priced << '\n';
    if (priced != config.mtp_num_hidden_layers)
      throw std::runtime_error("priced NEXTN draft KV layers differ from the MTP layers");
    const auto quant = qvac_grid::get_quant_config(argv[1], qvac_grid::Qwen3_5Model::packed_modules_mapping());
    if (!quant) {
      std::cout << "quantization=none\n";
      return 0;
    }
    const auto* modelopt = dynamic_cast<const qvac_grid::ModelOptQuantConfig*>(quant.get());
    std::cout << "quantization=" << quant->get_name() << " kv_cache="
              << (modelopt && modelopt->kv_cache_quant_algo() ? *modelopt->kv_cache_quant_algo()
                                                              : std::string("none"))
              << '\n';
    const std::string p = config.architecture == "Qwen3_5ForCausalLM"
                              ? "model.layers."
                              : "model.language_model.layers.";
    for (const char* module : {"0.linear_attn.in_proj_qkvz", "0.linear_attn.in_proj_ba",
                               "0.linear_attn.out_proj", "0.mlp.gate_up_proj", "0.mlp.down_proj",
                               "3.self_attn.qkv_proj", "3.self_attn.o_proj"})
      std::cout << "layer" << module << '=' << method(quant.get(), p + module)
                << '\n';
    std::cout << "lm_head=" << method(quant.get(), "lm_head", qvac_grid::LayerKind::ParallelLMHead)
              << "\nstatus=pass\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "qwen3_5_config_smoke: FAIL: " << error.what() << '\n';
    return 1;
  }
}
