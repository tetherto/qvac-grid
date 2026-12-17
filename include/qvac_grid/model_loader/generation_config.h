#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string_view>
#include <string>
#include <vector>
#include <utility>

namespace qvac_grid {

enum class SamplingDefaultsSource {
  Model,
  OpenAI,
};

// Unspecified request values are deliberately represented as optionals. This
// preserves the user value > generation_config > API default ordering.
struct SamplingParameters {
  std::optional<float> temperature;
  std::optional<std::int64_t> top_k;
  std::optional<float> top_p;
  std::optional<float> min_p;
  std::optional<float> repetition_penalty;
  float presence_penalty = 0.0F;
  float frequency_penalty = 0.0F;
  std::vector<std::int64_t> stop_token_ids;
  // The scheduler finishes a request at the token that completes one of these
  // strings.
  std::vector<std::string> stop_strs;
  std::vector<std::string> stop_regex_strs;
  std::uint32_t min_new_tokens = 0;
  bool ignore_eos = false;
  // The OpenAI APIs' seed: what deterministic inference samples from; unset,
  // kDefaultSamplingSeed (42).
  std::optional<std::uint64_t> seed;
  bool return_logprobs = false;
  std::uint32_t top_logprobs = 0;
  std::string constraint_kind;
  std::string constraint;
  // Prompt ends in thinking mode, so a grammar is deferred until the think-end
  // sequence has been generated.
  bool require_reasoning = false;
  std::vector<std::pair<std::int64_t, float>> logit_bias;
  SamplingDefaultsSource defaults_source = SamplingDefaultsSource::Model;
  // The API default when neither the request nor the generation config sets
  // temperature: 1.0, or 0.7 for /v1/responses (_DEFAULT_SAMPLING_PARAMS).
  float default_temperature = 1.0F;

  [[nodiscard]] static SamplingParameters greedy(
      std::optional<std::uint64_t> seed = std::nullopt);
};

struct ResolvedSamplingParameters {
  float temperature = 1.0F;
  std::int64_t top_k = -1;
  float top_p = 1.0F;
  float min_p = 0.0F;
  float repetition_penalty = 1.0F;
  float presence_penalty = 0.0F;
  float frequency_penalty = 0.0F;
  std::vector<std::int64_t> stop_token_ids;
  std::vector<std::string> stop_strs;
  // The longest stop string in tokens, set by whoever holds the tokenizer:
  // stop_str_max_len().
  std::int64_t stop_str_max_len = 0;
  std::vector<std::string> stop_regex_strs;
  std::int64_t stop_regex_max_len = 0;
  std::uint32_t min_new_tokens = 0;
  bool ignore_eos = false;
  std::optional<std::uint64_t> seed;
  bool return_logprobs = false;
  std::uint32_t top_logprobs = 0;
  std::string constraint_kind;
  std::string constraint;
  bool require_reasoning = false;
  std::vector<std::pair<std::int64_t, float>> logit_bias;

  void validate() const;
  [[nodiscard]] bool is_greedy() const noexcept { return top_k == 1; }
  [[nodiscard]] std::vector<std::int64_t> stopping_token_ids(
      const std::vector<std::int64_t>& model_eos_token_ids) const;
  // The min_new_tokens penalizer masks the union even when ignore_eos
  // disables termination.
  [[nodiscard]] std::vector<std::int64_t> min_new_tokens_stop_ids(
      const std::vector<std::int64_t>& model_eos_token_ids) const;
};

// Python-free representation of the Hugging Face generation_config.json fields
// the server consumes. Missing files and null fields are valid.
struct GenerationConfig {
  std::optional<std::int64_t> bos_token_id;
  std::optional<std::int64_t> pad_token_id;
  std::vector<std::int64_t> eos_token_ids;
  std::optional<bool> do_sample;
  std::optional<float> temperature;
  std::optional<std::int64_t> top_k;
  std::optional<float> top_p;
  std::optional<float> min_p;
  std::optional<float> repetition_penalty;

  [[nodiscard]] static GenerationConfig from_json(std::string_view contents);
  [[nodiscard]] static GenerationConfig from_model_directory(
      const std::filesystem::path& model_directory);

  [[nodiscard]] std::vector<std::int64_t> merged_eos_token_ids(
      const std::vector<std::int64_t>& model_eos_token_ids) const;
  [[nodiscard]] ResolvedSamplingParameters resolve(
      const SamplingParameters& request) const;
};

}  // namespace qvac_grid
