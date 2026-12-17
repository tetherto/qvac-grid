#include "qvac_grid/model_loader/generation_config.h"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

bool close(float left, float right) {
  return std::abs(left - right) < 1.0e-6F;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 2) {
      std::cerr << "usage: " << argv[0] << " MODEL_DIRECTORY\n";
      return 2;
    }

    const qvac_grid::GenerationConfig config =
        qvac_grid::GenerationConfig::from_model_directory(argv[1]);
    const bool checkpoint_values =
        config.bos_token_id == 248044 && config.pad_token_id == 248044 &&
        config.do_sample == true && config.temperature.has_value() &&
        close(*config.temperature, 1.0F) && config.top_k == 20 &&
        config.top_p.has_value() && close(*config.top_p, 0.95F) &&
        config.eos_token_ids ==
            std::vector<std::int64_t>({248046, 248044});

    const auto merged = config.merged_eos_token_ids({248044});
    const bool eos_union =
        merged == std::vector<std::int64_t>({248044, 248046});

    const auto model_defaults = config.resolve({});
    const bool model_precedence =
        close(model_defaults.temperature, 1.0F) &&
        model_defaults.top_k == 20 && close(model_defaults.top_p, 0.95F) &&
        close(model_defaults.min_p, 0.0F) &&
        close(model_defaults.repetition_penalty, 1.0F);

    qvac_grid::SamplingParameters openai;
    openai.defaults_source = qvac_grid::SamplingDefaultsSource::OpenAI;
    const auto openai_defaults = config.resolve(openai);
    const bool api_defaults = close(openai_defaults.temperature, 1.0F) &&
                              openai_defaults.top_k == -1 &&
                              close(openai_defaults.top_p, 1.0F);

    qvac_grid::SamplingParameters request = qvac_grid::SamplingParameters::greedy(7);
    request.top_k = 7;
    request.top_p = 0.5F;
    request.min_p = 0.1F;
    request.repetition_penalty = 1.25F;
    request.stop_token_ids = {9, 8, 9};
    request.ignore_eos = true;
    const auto resolved = config.resolve(request);
    const bool request_precedence =
        resolved.temperature == 1.0F && resolved.top_k == 1 &&
        close(resolved.top_p, 0.5F) && close(resolved.min_p, 0.1F) &&
        close(resolved.repetition_penalty, 1.25F) && resolved.seed == 7 &&
        resolved.ignore_eos &&
        resolved.stop_token_ids == std::vector<std::int64_t>({8, 9});
    qvac_grid::SamplingParameters stopping_request;
    stopping_request.stop_token_ids = {7};
    stopping_request.min_new_tokens = 2;
    const auto stopping = config.resolve(stopping_request);
    // Stop semantics (min_new_tokens, precedence) are update_finish_state's
    // (finish_state_smoke); this checks the resolved stop set.
    const bool exact_stopping =
        stopping.min_new_tokens == 2 &&
        stopping.stopping_token_ids(merged) ==
            std::vector<std::int64_t>({7, 248044, 248046}) &&
        resolved.stopping_token_ids(merged).empty() &&
        stopping.min_new_tokens_stop_ids(merged) ==
            std::vector<std::int64_t>({7, 248044, 248046}) &&
        resolved.min_new_tokens_stop_ids(merged) ==
            std::vector<std::int64_t>({8, 9, 248044, 248046});

    const auto scalar = qvac_grid::GenerationConfig::from_json(
        R"({"eos_token_id":42,"temperature":null,"do_sample":false})");
    const bool scalar_and_null =
        scalar.eos_token_ids == std::vector<std::int64_t>({42}) &&
        !scalar.temperature.has_value() && scalar.do_sample == false;

    bool invalid_rejected = false;
    try {
      qvac_grid::SamplingParameters invalid;
      invalid.top_k = 0;
      (void)config.resolve(invalid);
    } catch (const std::invalid_argument&) {
      invalid_rejected = true;
    }

    std::cout << "component=generation_config\n"
              << "checkpoint_values=" << (checkpoint_values ? "true" : "false")
              << "\neos_union=" << (eos_union ? "true" : "false")
              << "\nmodel_precedence=" << (model_precedence ? "true" : "false")
              << "\napi_defaults=" << (api_defaults ? "true" : "false")
              << "\nrequest_precedence=" << (request_precedence ? "true" : "false")
              << "\nexact_stopping=" << (exact_stopping ? "true" : "false")
              << "\nscalar_and_null=" << (scalar_and_null ? "true" : "false")
              << "\ninvalid_rejected=" << (invalid_rejected ? "true" : "false")
              << '\n';
    return checkpoint_values && eos_union && model_precedence && api_defaults &&
                   request_precedence && exact_stopping && scalar_and_null &&
                   invalid_rejected
               ? 0
               : 3;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 4;
  }
}
