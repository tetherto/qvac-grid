#include "qvac_grid/model_loader/generation_config.h"

#include "qvac_grid/utils/json.h"
#include "qvac_grid/sampling/stop_regex.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <string>

namespace qvac_grid {
namespace {

using Object = json::Value::Object;

const json::Value* optional(const Object& object, std::string_view key) {
  const auto found = object.find(key);
  if (found == object.end() || found->second.is_null()) return nullptr;
  return &found->second;
}

std::optional<std::int64_t> optional_integer(
    const Object& object, std::string_view key) {
  const auto* value = optional(object, key);
  if (value == nullptr) return std::nullopt;
  try {
    return value->integer();
  } catch (const std::runtime_error& error) {
    throw std::runtime_error(
        "Invalid generation config field " + std::string(key) + ": " +
        error.what());
  }
}

std::optional<float> optional_float(
    const Object& object, std::string_view key) {
  const auto* value = optional(object, key);
  return value == nullptr
             ? std::nullopt
             : std::optional<float>(static_cast<float>(value->number()));
}

std::vector<std::int64_t> integer_or_array(
    const Object& object, std::string_view key) {
  const auto* value = optional(object, key);
  if (value == nullptr) return {};
  if (!value->is_array()) {
    try {
      return {value->integer()};
    } catch (const std::runtime_error& error) {
      throw std::runtime_error(
          "Invalid generation config field " + std::string(key) + ": " +
          error.what());
    }
  }
  std::vector<std::int64_t> result;
  result.reserve(value->array().size());
  for (const auto& item : value->array()) {
    if (!item.is_null()) result.push_back(item.integer());
  }
  return result;
}

template <typename T>
T value_or(const std::optional<T>& requested,
           const std::optional<T>& model,
           SamplingDefaultsSource source,
           T fallback) {
  if (requested.has_value()) return *requested;
  if (source == SamplingDefaultsSource::Model && model.has_value()) {
    return *model;
  }
  return fallback;
}

}  // namespace

SamplingParameters SamplingParameters::greedy(std::optional<std::uint64_t> seed) {
  SamplingParameters result;
  result.temperature = 0.0F;
  result.seed = seed;
  return result;
}

void ResolvedSamplingParameters::validate() const {
  if (!std::isfinite(temperature) || temperature < 0.0F) {
    throw std::invalid_argument("temperature must be finite and nonnegative");
  }
  if (top_k != -1 && top_k < 1) {
    throw std::invalid_argument("top_k must be -1 or at least 1");
  }
  if (!std::isfinite(top_p) || top_p <= 0.0F || top_p > 1.0F) {
    throw std::invalid_argument("top_p must be in (0, 1]");
  }
  if (!std::isfinite(min_p) || min_p < 0.0F || min_p > 1.0F) {
    throw std::invalid_argument("min_p must be in [0, 1]");
  }
  if (!std::isfinite(repetition_penalty) || repetition_penalty <= 0.0F ||
      repetition_penalty > 2.0F) {
    throw std::invalid_argument("repetition_penalty must be in (0, 2]");
  }
  if (!std::isfinite(presence_penalty) || presence_penalty < -2.0F ||
      presence_penalty > 2.0F) {
    throw std::invalid_argument("presence_penalty must be in [-2, 2]");
  }
  if (!std::isfinite(frequency_penalty) || frequency_penalty < -2.0F ||
      frequency_penalty > 2.0F) {
    throw std::invalid_argument("frequency_penalty must be in [-2, 2]");
  }
}

std::vector<std::int64_t> ResolvedSamplingParameters::stopping_token_ids(
    const std::vector<std::int64_t>& model_eos_token_ids) const {
  if (ignore_eos) return {};
  return min_new_tokens_stop_ids(model_eos_token_ids);
}

std::vector<std::int64_t> ResolvedSamplingParameters::min_new_tokens_stop_ids(
    const std::vector<std::int64_t>& model_eos_token_ids) const {
  std::vector<std::int64_t> result = model_eos_token_ids;
  result.insert(result.end(), stop_token_ids.begin(), stop_token_ids.end());
  std::sort(result.begin(), result.end());
  result.erase(std::unique(result.begin(), result.end()), result.end());
  return result;
}

GenerationConfig GenerationConfig::from_json(std::string_view contents) {
  const json::Value root_value = json::parse(contents);
  const Object& root = root_value.object();
  GenerationConfig result;
  result.bos_token_id = optional_integer(root, "bos_token_id");
  result.pad_token_id = optional_integer(root, "pad_token_id");
  result.eos_token_ids = integer_or_array(root, "eos_token_id");
  if (const auto* value = optional(root, "do_sample")) {
    result.do_sample = value->boolean();
  }
  result.temperature = optional_float(root, "temperature");
  result.top_k = optional_integer(root, "top_k");
  result.top_p = optional_float(root, "top_p");
  result.min_p = optional_float(root, "min_p");
  result.repetition_penalty = optional_float(root, "repetition_penalty");
  return result;
}

GenerationConfig GenerationConfig::from_model_directory(
    const std::filesystem::path& model_directory) {
  const auto path = model_directory / "generation_config.json";
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  if (!input) {
    if (!std::filesystem::exists(path)) return {};
    throw std::runtime_error("Could not open " + path.string());
  }
  const std::streamsize size = input.tellg();
  if (size < 0) {
    throw std::runtime_error("Could not determine the size of " + path.string());
  }
  std::string contents(static_cast<std::size_t>(size), '\0');
  input.seekg(0);
  if (size != 0 && !input.read(contents.data(), size)) {
    throw std::runtime_error("Could not read " + path.string());
  }
  return from_json(contents);
}

std::vector<std::int64_t> GenerationConfig::merged_eos_token_ids(
    const std::vector<std::int64_t>& model_eos_token_ids) const {
  std::vector<std::int64_t> result = model_eos_token_ids;
  result.insert(result.end(), eos_token_ids.begin(), eos_token_ids.end());
  std::sort(result.begin(), result.end());
  result.erase(std::unique(result.begin(), result.end()), result.end());
  return result;
}

ResolvedSamplingParameters GenerationConfig::resolve(
    const SamplingParameters& request) const {
  ResolvedSamplingParameters result;
  result.temperature = value_or(
      request.temperature, temperature, request.defaults_source,
      request.default_temperature);
  result.top_k = value_or(
      request.top_k, top_k, request.defaults_source, std::int64_t{-1});
  result.top_p =
      value_or(request.top_p, top_p, request.defaults_source, 1.0F);
  result.min_p =
      value_or(request.min_p, min_p, request.defaults_source, 0.0F);
  result.repetition_penalty = value_or(
      request.repetition_penalty,
      repetition_penalty,
      request.defaults_source,
      1.0F);
  result.presence_penalty = request.presence_penalty;
  result.frequency_penalty = request.frequency_penalty;
  // Near-zero temperature is normalized to the canonical form
  // temperature=1/top_k=1; choose_token() still takes the direct argmax path.
  if (result.temperature >= 0.0F && result.temperature < 1.0e-6F) {
    result.temperature = 1.0F;
    result.top_k = 1;
  }
  result.stop_token_ids = request.stop_token_ids;
  for (const std::int64_t token : result.stop_token_ids) {
    if (token < 0) {
      throw std::invalid_argument("stop_token_ids must be nonnegative");
    }
  }
  std::sort(result.stop_token_ids.begin(), result.stop_token_ids.end());
  result.stop_token_ids.erase(
      std::unique(result.stop_token_ids.begin(), result.stop_token_ids.end()),
      result.stop_token_ids.end());
  // At most 32 stop strings.
  if (request.stop_strs.size() > 32)
    throw std::invalid_argument("at most 32 stop strings are allowed, got " +
                                std::to_string(request.stop_strs.size()));
  result.stop_strs = request.stop_strs;
  result.stop_regex_strs = request.stop_regex_strs;
  result.stop_regex_max_len = stop_regex_max_len(request.stop_regex_strs);
  result.ignore_eos = request.ignore_eos;
  result.min_new_tokens = request.min_new_tokens;
  result.seed = request.seed;
  result.return_logprobs = request.return_logprobs;
  result.top_logprobs = request.top_logprobs;
  result.constraint_kind = request.constraint_kind;
  result.require_reasoning = request.require_reasoning;
  result.constraint = request.constraint;
  result.logit_bias = request.logit_bias;
  if (result.top_logprobs > 20)
    throw std::invalid_argument("top_logprobs must be in [0, 20]");
  if (!result.constraint_kind.empty() && result.constraint.empty())
    throw std::invalid_argument("constrained decoding payload is empty");
  if (!result.constraint_kind.empty() && result.constraint_kind != "json_schema" &&
      result.constraint_kind != "regex" && result.constraint_kind != "grammar" &&
      result.constraint_kind != "full_assistant_ebnf" && result.constraint_kind != "structural_tag")
    throw std::invalid_argument("unknown constrained decoding kind");
  for (const auto &[token, bias] : result.logit_bias)
    if (token < 0 || !std::isfinite(bias) || bias < -100.0F || bias > 100.0F)
      throw std::invalid_argument(
          "logit_bias IDs must be nonnegative and values must be in [-100,100]");
  result.validate();
  return result;
}

}  // namespace qvac_grid
