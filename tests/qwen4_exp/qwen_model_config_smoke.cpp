#include "qvac_grid/models/qwen4_exp/qwen_model_config.h"

#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char** argv) {
  try {
    if (argc == 2 && std::string(argv[1]) == "--tp-guard") {
      // The topology error precedes checkpoint/shape validation, even when no
      // checkpoint exists. Head divisibility and package coverage follow it.
      for (const auto tp : {1, 2, 4, 8}) qvac_grid::require_qwen_tensor_parallel_size(tp);
      for (const auto tp : {-1, 0}) {
        const auto expected = "Qwen4Exp requires a positive --tp-size (got " +
                              std::to_string(tp) + ")";
        bool rejected = false;
        try {
          qvac_grid::QwenModelConfig{}.validate_runtime_compatibility(tp, 1);
        } catch (const std::invalid_argument &error) {
          rejected = error.what() == expected;
        }
        if (!rejected) throw std::runtime_error("missing TP refusal: " + expected);
      }
      std::cout << "PASS non-positive TP rejected before checkpoint validation\n";
      return 0;
    }
    if (argc != 2) {
      std::cerr << "usage: " << argv[0] << " MODEL_DIRECTORY\n";
      return 2;
    }
    const qvac_grid::QwenModelConfig config =
        qvac_grid::QwenModelConfig::from_model_directory(argv[1]);
    config.validate_runtime_compatibility(2, 131072);
    const bool layers = config.num_hidden_layers == 48 &&
                        config.layer_types.size() == 48 &&
                        !config.layer_uses_qsa(0) &&
                        config.layer_uses_qsa(3) &&
                        config.layer_uses_qsa(47);
    const bool ple = config.ple_layer_ids.size() == 1 &&
                     !config.layer_has_ple(0) && config.layer_has_ple(1);
    const bool dimensions = config.hidden_size == 2560 &&
                            config.vocab_size == 248320 &&
                            config.eos_token_ids ==
                                std::vector<std::int64_t>({248044}) &&
                            config.num_experts == 512 &&
                            config.num_experts_per_tok == 10 &&
                            config.mrope_interleaved &&
                            config.mrope_section ==
                                std::vector<std::int64_t>({11, 11, 10}) &&
                            config.fp8_weight_block_size ==
                                std::vector<std::int64_t>({128, 128});

    bool rejected_incompatible = false;
    try {
      qvac_grid::QwenModelConfig incompatible = config;
      incompatible.head_dim = 128;
      incompatible.validate_runtime_compatibility(2, 131072);
    } catch (const std::runtime_error& error) {
      rejected_incompatible =
          std::string(error.what()).find("head_dim=128") != std::string::npos;
    }

    config.validate_runtime_compatibility(4, 131072);
    bool rejected_tp3 = false;
    try {
      config.validate_runtime_compatibility(3, 131072);
    } catch (const std::runtime_error& error) {
      rejected_tp3 = std::string(error.what()).find(
                         "not divisible by tensor_parallel_size=3") != std::string::npos;
    }

    bool rejected_oversized_context = false;
    try {
      config.validate_runtime_compatibility(2, 131073);
    } catch (const std::runtime_error& error) {
      rejected_oversized_context =
          std::string(error.what()).find("QSA compact-cache limit 131072") !=
          std::string::npos;
    }

    std::cout << "component=qwen_model_config\n"
              << "model_type=" << config.model_type << "\n"
              << "text_model_type=" << config.text_model_type << "\n"
              << "layers=" << config.num_hidden_layers << "\n"
              << "ple_layer_id="
              << (config.ple_layer_ids.empty() ? -1 : config.ple_layer_ids.front())
              << "\n"
              << "config_driven_layers=" << (layers ? "true" : "false") << "\n"
              << "config_driven_ple=" << (ple ? "true" : "false") << "\n"
              << "incompatible_rejected="
              << (rejected_incompatible ? "true" : "false") << "\n"
              << "oversized_context_rejected="
              << (rejected_oversized_context ? "true" : "false") << "\n"
              << "tp3_rejected=" << (rejected_tp3 ? "true" : "false") << "\n";
    return layers && ple && dimensions && rejected_incompatible &&
                   rejected_oversized_context && rejected_tp3
               ? 0
               : 3;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 4;
  }
}
