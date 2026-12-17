#include "qvac_grid/models/qwen4_exp/qwen_artifact_package.h"
#include "qvac_grid/models/qwen4_exp/qwen_generation.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace {

struct BenchmarkOptions {
  std::filesystem::path model_directory;
  std::filesystem::path artifact_directory;
  std::int64_t layers = 0;
  std::uint32_t max_new_tokens = 1000;
  std::size_t prompt_tokens = 10000;
  std::size_t tensor_parallel_size = 2;
};

void print_usage(const char *program, std::ostream &output) {
  output << "usage: " << program
         << " --model MODEL --artifacts ARTIFACTS [--layers N]"
            " [--max-new-tokens N] [--prompt-tokens N] [--tp-size N]\n"
            "\n"
            "ARTIFACTS may be either the package root containing sm90/ and"
            " registry/, or the target directory containing manifest.json.\n";
}

std::string_view option_value(int &index, int argc, char **argv,
                              std::string_view option) {
  if (index + 1 >= argc) {
    throw std::invalid_argument(std::string(option) + " requires a value");
  }
  return argv[++index];
}

template <typename Integer>
Integer parse_unsigned(std::string_view option, std::string_view text) {
  static_assert(std::numeric_limits<Integer>::is_integer);
  if (text.empty() || text.front() == '-') {
    throw std::invalid_argument(std::string(option) +
                                " must be a non-negative integer");
  }
  std::size_t consumed = 0;
  const unsigned long long parsed = std::stoull(std::string(text), &consumed);
  if (consumed != text.size() ||
      parsed > static_cast<unsigned long long>(
                   std::numeric_limits<Integer>::max())) {
    throw std::invalid_argument(std::string(option) + " is out of range");
  }
  return static_cast<Integer>(parsed);
}

BenchmarkOptions parse_options(int argc, char **argv) {
  BenchmarkOptions result;
  std::unordered_set<std::string> seen;
  for (int index = 1; index < argc; ++index) {
    const std::string option(argv[index]);
    if (option == "--help" || option == "-h") {
      print_usage(argv[0], std::cout);
      std::exit(0);
    }
    if (!seen.emplace(option).second) {
      throw std::invalid_argument(option + " may only be specified once");
    }
    const std::string_view value = option_value(index, argc, argv, option);
    if (option == "--model") {
      result.model_directory = value;
    } else if (option == "--artifacts") {
      result.artifact_directory = value;
    } else if (option == "--layers") {
      result.layers = parse_unsigned<std::int64_t>(option, value);
    } else if (option == "--max-new-tokens") {
      result.max_new_tokens = parse_unsigned<std::uint32_t>(option, value);
    } else if (option == "--prompt-tokens") {
      result.prompt_tokens = parse_unsigned<std::size_t>(option, value);
    } else if (option == "--tp-size") {
      result.tensor_parallel_size = parse_unsigned<std::size_t>(option, value);
    } else {
      throw std::invalid_argument("unknown option: " + option);
    }
  }
  if (result.model_directory.empty() || result.artifact_directory.empty()) {
    throw std::invalid_argument("--model and --artifacts are required");
  }
  if (result.max_new_tokens == 0 || result.prompt_tokens == 0) {
    throw std::invalid_argument(
        "--max-new-tokens and --prompt-tokens must be positive");
  }
  if (result.tensor_parallel_size != 2) {
    throw std::invalid_argument("single-request benchmark requires TP2");
  }
  return result;
}

double median(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  const std::size_t middle = values.size() / 2;
  return values.size() % 2 == 0 ? (values[middle - 1] + values[middle]) / 2.0
                                : values[middle];
}

void print_values(const char *name, const std::vector<double> &values) {
  std::cout << name << "=";
  for (std::size_t index = 0; index < values.size(); ++index) {
    if (index != 0)
      std::cout << ",";
    std::cout << values[index];
  }
  std::cout << "\n";
}

} // namespace

int main(int argc, char **argv) {
  try {
    const BenchmarkOptions options = parse_options(argc, argv);
    qvac_grid::QwenArtifactPackage package = qvac_grid::resolve_qwen_artifact_package(
        options.artifact_directory, options.tensor_parallel_size);
    qvac_grid::install_qwen_artifact_package(package);

    const std::size_t repeats =
        std::getenv("QVAC_GRID_BENCH_REPEATS")
            ? std::stoull(std::getenv("QVAC_GRID_BENCH_REPEATS"))
            : 3;
    const std::size_t warmup_repeats =
        std::getenv("QVAC_GRID_BENCH_WARMUP_REPEATS")
            ? std::stoull(std::getenv("QVAC_GRID_BENCH_WARMUP_REPEATS"))
            : 2;
    if (repeats == 0)
      throw std::invalid_argument("QVAC_GRID_BENCH_REPEATS must be positive");

    const std::int64_t capacity = static_cast<std::int64_t>(
        options.prompt_tokens +
        static_cast<std::size_t>(options.max_new_tokens));
    const auto startup_begin = std::chrono::steady_clock::now();
    qvac_grid::QwenGeneration generation(options.model_directory,
                                   std::move(package.artifacts), {0, 1},
                                   capacity, options.layers);
    const double startup_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - startup_begin).count();
    const std::vector<std::uint32_t> prompt(options.prompt_tokens, 9419);
    auto sampling = qvac_grid::QwenSamplingParameters::greedy();
    sampling.ignore_eos = true;

    std::vector<double> prefill_rates;
    std::vector<double> ttfts;
    std::vector<double> decode_rates;
    prefill_rates.reserve(repeats);
    ttfts.reserve(repeats);
    decode_rates.reserve(repeats);
    bool correct = generation.spawned_before_cuda() &&
                   generation.workers_python_free();

    for (std::size_t repeat = 0; repeat < warmup_repeats; ++repeat) {
      const qvac_grid::QwenGenerationResult result = generation.generate_token_ids(
          prompt, options.max_new_tokens, sampling);
      if (std::getenv("QVAC_GRID_BENCH_DUMP_TOKENS") != nullptr) {
        std::cerr << "warmup_tokens=";
        for (std::uint32_t token : result.output_token_ids)
          std::cerr << token << ',';
        std::cerr << '\n';
      }
      correct =
          correct &&
          result.output_token_ids.size() == options.max_new_tokens &&
          std::all_of(result.output_token_ids.begin(),
                      result.output_token_ids.end(),
                      [](std::uint32_t token) { return token == 9419; });
    }

    for (std::size_t repeat = 0; repeat < repeats; ++repeat) {
      const qvac_grid::QwenGenerationResult result = generation.generate_token_ids(
          prompt, options.max_new_tokens, sampling);
      if (std::getenv("QVAC_GRID_BENCH_DUMP_TOKENS") != nullptr) {
        std::cerr << "measured_tokens=";
        for (std::uint32_t token : result.output_token_ids)
          std::cerr << token << ',';
        std::cerr << '\n';
      }
      prefill_rates.push_back(static_cast<double>(options.prompt_tokens) /
                              result.prefill_seconds);
      ttfts.push_back(result.ttft_seconds);
      const double decode_window = result.makespan_seconds - result.ttft_seconds;
      decode_rates.push_back(
          options.max_new_tokens > 1 && decode_window > 0.0
              ? static_cast<double>(options.max_new_tokens - 1) / decode_window
              : 0.0);
      correct =
          correct &&
          result.output_token_ids.size() == options.max_new_tokens &&
          std::all_of(result.output_token_ids.begin(),
                      result.output_token_ids.end(),
                      [](std::uint32_t token) { return token == 9419; }) &&
          result.request_mapping_cleared && result.kv_page_table_cleared &&
          result.mamba_state_cleared && result.plan_consensus &&
          result.result_consensus;
    }

    std::cout << "component=qwen_single_request_benchmark\n"
              << "layers=" << options.layers << "\n"
              << "devices=" << options.tensor_parallel_size << "\n"
              << "prompt_tokens=" << options.prompt_tokens << "\n"
              << "generated_tokens=" << options.max_new_tokens << "\n"
              << "warmup_repeats=" << warmup_repeats << "\n"
              << "benchmark_repeats=" << repeats << "\n"
              << "startup_seconds=" << startup_seconds << "\n";
    print_values("prefill_tokens_per_second_runs", prefill_rates);
    std::cout << "median_prefill_tokens_per_second=" << median(prefill_rates)
              << "\n";
    print_values("ttft_seconds_runs", ttfts);
    std::cout << "median_ttft_seconds=" << median(ttfts) << "\n";
    print_values("end_to_end_decode_tokens_per_second_runs", decode_rates);
    std::cout << "median_end_to_end_decode_tokens_per_second="
              << median(decode_rates) << "\n"
              << "correctness=" << (correct ? "true" : "false") << "\n";
    return correct ? 0 : 3;
  } catch (const std::exception &error) {
    std::cerr << error.what() << "\n";
    return 4;
  }
}
