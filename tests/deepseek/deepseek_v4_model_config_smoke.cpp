#include "qvac_grid/models/deepseek_v4/deepseek_v4_model_config.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>

int main(int argc, char** argv) {
  try {
    if (argc != 2) {
      std::cerr << "usage: " << argv[0] << " MODEL_DIRECTORY\n";
      return 2;
    }
    const auto config =
        qvac_grid::DeepseekV4ModelConfig::from_model_directory(argv[1]);
    config.validate_runtime_compatibility(4, 131072);
    bool tp3_rejected = false;
    std::string diagnostic;
    try {
      config.validate_runtime_compatibility(3, 131072);
    } catch (const std::runtime_error& error) {
      diagnostic = error.what();
      tp3_rejected = diagnostic.find("TP3") != std::string::npos &&
                     diagnostic.find("not divisible") != std::string::npos;
    }
    // rope_scaling is read from config.json (the precompute_freqs_cis
    // arguments); the validated-but-unsupported keys keep their defaults.
    const bool rope_exact =
        config.rope_scaling_type == "yarn" &&
        config.rope_scaling_factor == 16.0 &&
        config.rope_scaling_beta_fast == 32.0 &&
        config.rope_scaling_beta_slow == 1.0 &&
        config.rope_scaling_original_max_position_embeddings == 65536 &&
        config.first_k_dense_replace == 0 && config.moe_layer_freq == 1 &&
        !config.router_fp32 && !config.enable_lm_head_fp32;
    std::ifstream config_file(
        std::filesystem::path(argv[1]) / "config.json", std::ios::binary);
    const std::string config_text((std::istreambuf_iterator<char>(config_file)),
                                  std::istreambuf_iterator<char>());
    const auto rejects = [&](const std::string& injected) {
      const std::string patched = "{" + injected + "," +
          config_text.substr(config_text.find('{') + 1);
      try {
        (void)qvac_grid::DeepseekV4ModelConfig::from_json(patched);
      } catch (const std::runtime_error&) {
        return true;
      }
      return false;
    };
    const bool unsupported_rejected =
        rejects("\"router_fp32\": true") &&
        rejects("\"enable_lm_head_fp32\": true") &&
        rejects("\"first_k_dense_replace\": 1") &&
        rejects("\"moe_layer_freq\": 2") &&
        !rejects("\"router_fp32\": false") &&
        !rejects("\"first_k_dense_replace\": 0");
    // DSpark draft keys: sample_from_anchor defaults to true and the V4
    // Markov head pins "vanilla"; gated/rnn heads are rejected.
    const auto parse = [&](const std::string& injected) {
      return qvac_grid::DeepseekV4ModelConfig::from_json(
          "{" + injected + "," +
          config_text.substr(config_text.find('{') + 1));
    };
    const bool dspark_keys_exact =
        config.dspark_sample_from_anchor &&
        config.dspark_markov_head_type == "vanilla" &&
        rejects("\"markov_head_type\": \"gated\"") &&
        rejects("\"dspark_markov_head_type\": \"rnn\"") &&
        !rejects("\"markov_head_type\": \"Vanilla\"") &&
        !parse("\"sample_from_anchor\": false").dspark_sample_from_anchor &&
        parse("\"sample_from_anchor\": true").dspark_sample_from_anchor &&
        parse("\"dspark_markov_head_type\": \"vanilla\", "
              "\"markov_head_type\": \"gated\"")
                .dspark_markov_head_type == "vanilla";
    const bool exact = rope_exact && unsupported_rejected &&
                       dspark_keys_exact &&
                       config.hidden_size == 4096 &&
                       config.num_hidden_layers == 43 &&
                       config.num_attention_heads == 64 &&
                       config.index_n_heads == 64 &&
                       config.n_routed_experts == 256 &&
                       config.num_experts_per_tok == 6 &&
                       config.dspark_block_size == 5 &&
                       config.weight_block_size ==
                           std::vector<std::int64_t>({128, 128});
    std::cout << "component=deepseek_v4_model_config\n"
              << "tp4_valid=true\n"
              << "tp3_rejected=" << (tp3_rejected ? "true" : "false")
              << "\n"
              << "tp3_diagnostic=" << diagnostic << "\n"
              << "rope_scaling_exact=" << (rope_exact ? "true" : "false")
              << "\nunsupported_keys_rejected="
              << (unsupported_rejected ? "true" : "false")
              << "\ndspark_keys_exact="
              << (dspark_keys_exact ? "true" : "false")
              << "\nsample_from_anchor="
              << (config.dspark_sample_from_anchor ? "true" : "false")
              << "\nmarkov_head_type=" << config.dspark_markov_head_type
              << "\n";
    return exact && tp3_rejected ? 0 : 3;
  } catch (const std::exception& error) {
    std::cerr << "deepseek_v4_model_config_smoke: FAIL: " << error.what()
              << '\n';
    return 1;
  }
}
