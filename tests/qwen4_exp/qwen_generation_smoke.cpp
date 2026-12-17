#include <torch/torch.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "qvac_grid/models/qwen4_exp/qwen_generation.h"
#include "qvac_grid/distributed/rank_consensus_checker.h"
#include "qvac_grid/entrypoints/server_args.h"

namespace {
bool python_runtime_mapped() {
  std::ifstream maps("/proc/self/maps");
  std::string line;
  while (std::getline(maps, line))
    if (line.find("libpython") != std::string::npos)
      return true;
  return false;
}

double median(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  const std::size_t middle = values.size() / 2;
  return values.size() % 2 == 0 ? (values[middle - 1] + values[middle]) / 2.0
                                : values[middle];
}

double percentile95(std::vector<double> values) {
  if (values.empty())
    return 0.0;
  std::sort(values.begin(), values.end());
  const std::size_t index = std::min<std::size_t>(
      (values.size() * 95 + 99) / 100 - 1, values.size() - 1);
  return values[index];
}
} // namespace

int main(int argc, char **argv) {
  try {
    if (argc < 5 || argc > 9) {
      std::cerr << "usage: " << argv[0]
                << " MODEL COMMON_OPS QWEN_KERNEL_MANIFEST QSA_SO"
                   " [LAYERS] [MAX_NEW_TOKENS] [PROMPT_TOKENS] [DEVICES]\n";
      return 2;
    }
    qvac_grid::QwenKernelArtifacts artifacts;
    artifacts.common_ops = argv[2];
    artifacts.qsa_indexer_module = argv[4];
    if (const char *flash = std::getenv("QVAC_GRID_FLASH_ATTN_OPS"))
      artifacts.flash_attention_ops = flash;
    if (const char *module = std::getenv("QVAC_GRID_FLASHINFER_TRTLLM_COMM"))
      artifacts.trtllm_communication_module = module;
    // The rank workers open the Qwen4Exp kernel package, which compiles its
    // Triton and CuTe DSL kernels at run time, from the exported manifest
    // (ModelRunner also requires QVAC_GRID_MODEL_REGISTRY beside it).
    if (::setenv("QVAC_GRID_KERNEL_MANIFEST", argv[3], 1) != 0)
      throw std::runtime_error("failed to set QVAC_GRID_KERNEL_MANIFEST");
    const std::int64_t layer_limit = argc >= 6 ? std::stoll(argv[5]) : 0;
    const qvac_grid::QwenModelConfig config =
        qvac_grid::QwenModelConfig::from_model_directory(argv[1]);
    const std::int64_t layers =
        layer_limit == 0 ? config.num_hidden_layers : layer_limit;
    const std::uint32_t max_new_tokens =
        argc >= 7 ? static_cast<std::uint32_t>(std::stoul(argv[6])) : 1;
    const std::size_t prompt_tokens =
        argc >= 8 ? static_cast<std::size_t>(std::stoull(argv[7])) : 1;
    const std::size_t device_count =
        argc == 9 ? static_cast<std::size_t>(std::stoull(argv[8])) : 2;
    if (device_count != 2) {
      throw std::invalid_argument(
          "scheduler generation smoke requires DEVICES=2");
    }
    std::vector<int> devices;
    devices.reserve(device_count);
    for (std::size_t index = 0; index < device_count; ++index)
      devices.push_back(static_cast<int>(index));
    const char *same_device = std::getenv("QVAC_GRID_SAME_DEVICE_TP");
    if (same_device != nullptr && *same_device != '\0') {
      std::fill(devices.begin(), devices.end(), std::stoi(same_device));
    }
    const std::size_t expected_workers =
        same_device != nullptr && *same_device != '\0' ? 1 : device_count;
    const std::int64_t capacity = std::max<std::int64_t>(
        2052, static_cast<std::int64_t>(prompt_tokens + max_new_tokens));
    const std::size_t requested_max_running_requests =
        std::getenv("QVAC_GRID_MAX_RUNNING_REQUESTS")
            ? std::stoull(std::getenv("QVAC_GRID_MAX_RUNNING_REQUESTS"))
            : 16;
    // Explicit values are constraints.  With zero/unset values the rank
    // workers profile free memory after weights and report the resolved pool
    // capacities in Ready; every result must preserve those agreed values.
    const char *max_mamba_value =
        std::getenv("QVAC_GRID_MAX_MAMBA_CACHE_SIZE");
    const bool explicit_mamba_slots =
        max_mamba_value != nullptr && *max_mamba_value != '\0' &&
        std::stoll(max_mamba_value) != 0;
    const std::int64_t requested_mamba_slots =
        explicit_mamba_slots ? std::stoll(max_mamba_value) : 0;
    const char *max_total_value = std::getenv("QVAC_GRID_MAX_TOTAL_TOKENS");
    const bool explicit_max_total =
        max_total_value != nullptr && *max_total_value != '\0' &&
        std::stoll(max_total_value) != 0;
    const std::int64_t requested_max_total =
        explicit_max_total ? std::stoll(max_total_value) : 0;
    // The scheduling arguments the server passes its scheduler processes (the
    // defaults), with the variables this test has always honoured.
    qvac_grid::ScheduleArguments schedule;
    if (const char *value = std::getenv("QVAC_GRID_MAX_PREFILL_TOKENS"))
      schedule.max_prefill_tokens = std::stoll(value);
    const char *graph_value = std::getenv("QVAC_GRID_CUDA_GRAPH");
    schedule.disable_cuda_graph =
        graph_value == nullptr || std::string_view(graph_value).empty() ||
        std::string_view(graph_value) == "0" || std::string_view(graph_value) == "false" ||
        std::string_view(graph_value) == "off";
    if (const char *value = std::getenv("QVAC_GRID_MEM_FRACTION_STATIC"))
      schedule.mem_fraction_static = std::stod(value);
    auto server_args = std::make_shared<qvac_grid::ServerArgs>();
    server_args->max_running_requests = requested_max_running_requests;
    server_args->max_running_requests_explicit = true;
    server_args->max_total_tokens = requested_max_total;
    server_args->max_total_tokens_explicit = explicit_max_total;
    server_args->max_mamba_cache_size = requested_mamba_slots;
    server_args->disable_radix_cache = std::getenv("QVAC_GRID_DISABLE_RADIX_CACHE") != nullptr;
    if (const char* value = std::getenv("QVAC_GRID_CHUNKED_PREFILL_SIZE"))
      server_args->chunked_prefill_size = std::stoll(value);
    if (const char* value = std::getenv("QVAC_GRID_MAMBA_TRACK_INTERVAL"))
      server_args->mamba_track_interval = std::stoll(value);
    if (const char* value = std::getenv("QVAC_GRID_CUDA_GRAPH_BATCH_SIZES"))
      server_args->cuda_graph_batch_sizes = value;
    // The launch's own resolution (the mamba radix-cache strategy among
    // others), as the server resolves its flags before any rank starts.
    server_args->model_path = argv[1];
    server_args->tp_size = device_count;
    server_args->ep_size = device_count;
    server_args->context_length = static_cast<std::uint32_t>(capacity);
    server_args->context_length_explicit = true;
    qvac_grid::resolve_server_args(*server_args);
    qvac_grid::QwenGeneration generation(argv[1], artifacts, devices, capacity,
                                   layer_limit, false, std::nullopt, {}, schedule, 0.9, false,
                                   requested_max_running_requests, std::move(server_args));
    const std::vector<std::int64_t> worker_pids =
        generation.worker_process_ids();
    const bool worker_processes =
        generation.spawned_before_cuda() &&
        generation.worker_count() == expected_workers &&
        worker_pids.size() == expected_workers &&
        std::all_of(
            worker_pids.begin(), worker_pids.end(),
            [](std::int64_t pid) { return pid > 0 && pid != getpid(); }) &&
        std::adjacent_find(worker_pids.begin(), worker_pids.end()) ==
            worker_pids.end();
    const std::vector<std::uint32_t> prompt_ids(prompt_tokens, 9419);
    auto benchmark_sampling = qvac_grid::QwenSamplingParameters::greedy();
    benchmark_sampling.ignore_eos =
        std::getenv("QVAC_GRID_IGNORE_EOS") != nullptr;
    auto run = [&]() {
      return generation.generate_token_ids(prompt_ids, max_new_tokens,
                                           benchmark_sampling);
    };
    if (std::getenv("QVAC_GRID_PROFILE_WARMUP") != nullptr) {
      const char *requested_phase = std::getenv("QVAC_GRID_CUDA_PROFILE");
      if (requested_phase == nullptr) {
        (void)run();
      } else {
        const std::string phase(requested_phase);
        unsetenv("QVAC_GRID_CUDA_PROFILE");
        (void)run();
        setenv("QVAC_GRID_CUDA_PROFILE", phase.c_str(), 1);
      }
    }
    std::size_t benchmark_repeats = 1;
    if (const char *value = std::getenv("QVAC_GRID_BENCH_REPEATS")) {
      benchmark_repeats = std::stoull(value);
      if (benchmark_repeats == 0) {
        throw std::invalid_argument("QVAC_GRID_BENCH_REPEATS must be positive");
      }
    }
    std::vector<qvac_grid::QwenGenerationResult> runs;
    std::vector<double> serial_run_seconds;
    runs.reserve(benchmark_repeats);
    serial_run_seconds.reserve(benchmark_repeats);
    for (std::size_t index = 0; index < benchmark_repeats; ++index) {
      const auto started = std::chrono::steady_clock::now();
      runs.push_back(run());
      serial_run_seconds.push_back(
          std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                        started)
              .count());
    }
    const qvac_grid::QwenGenerationResult &result = runs.back();
    const bool tokenized = result.prompt_token_ids == prompt_ids;
    const bool generated = !result.output_token_ids.empty();
    const bool outputs_consistent =
        generated && std::all_of(runs.begin(), runs.end(),
                                 [&](const qvac_grid::QwenGenerationResult &current) {
                                   return current.output_token_ids ==
                                          result.output_token_ids;
                                 });
    const bool outputs_all_equal =
        generated &&
        std::all_of(
            runs.begin(), runs.end(),
            [&](const qvac_grid::QwenGenerationResult &current) {
              return current.output_token_ids == result.output_token_ids &&
                     std::all_of(current.output_token_ids.begin(),
                                 current.output_token_ids.end(),
                                 [&](std::uint32_t token) {
                                   return token ==
                                          result.output_token_ids.front();
                                 });
            });
    // A request that reaches its length limit is not scheduled for another
    // step (its in-flight step is known to finish it), so with nothing else
    // running its result is processed in an idle epoch and the result
    // reports the pools with its request slot, KV pages and recurrent slots
    // already given back. Any other finish is detected only after the next
    // decode step launched with the request riding it, so that result still
    // reports what the request holds. The flush_cache at the end confirms
    // everything is given back.
    const auto riding = [](const qvac_grid::QwenGenerationResult &current) {
      return !current.finish_reason ||
             current.finish_reason->kind != qvac_grid::QwenFinishReasonKind::Length;
    };
    const bool request_pool = std::all_of(
        runs.begin(), runs.end(),
        [&](const qvac_grid::QwenGenerationResult &current) {
          return current.request_slot > 0 &&
                 current.request_pool_capacity ==
                     result.request_pool_capacity &&
                 current.request_pool_capacity > 0 &&
                 current.request_pool_capacity <=
                     requested_max_running_requests &&
                 current.request_pool_available_after ==
                     current.request_pool_capacity - (riding(current) ? 1 : 0);
        });
    // Radix behavior for a prompt repeated serially: each prefill chunk of at
    // least 64 tokens checkpoints its last 64-aligned length; a repeat keeps
    // one token to compute and reuses the deepest checkpoint below the prompt
    // length. A prompt ending on a page boundary reuses nothing on its first
    // repeat, which checkpoints the branching point one page earlier instead;
    // later repeats reuse that.
    const bool radix_enabled =
        std::getenv("QVAC_GRID_DISABLE_RADIX_CACHE") == nullptr;
    const auto logical = static_cast<std::int64_t>(prompt_ids.size());
    std::vector<std::int64_t> chunk_checkpoints;
    if (radix_enabled) {
      constexpr std::int64_t chunk = 8192;
      for (std::int64_t begin = 0; begin < logical; begin += chunk) {
        const std::int64_t end = std::min(begin + chunk, logical);
        if (end - begin >= 64)
          chunk_checkpoints.push_back(begin + (end - begin) / 64 * 64);
      }
    }
    std::int64_t first_repeat_hit = 0;
    for (const std::int64_t checkpoint : chunk_checkpoints)
      if (checkpoint <= logical - 1)
        first_repeat_hit = checkpoint;
    const bool branching_checkpoint =
        !chunk_checkpoints.empty() && logical % 64 == 0 &&
        logical - 64 > first_repeat_hit;
    const std::int64_t tree_tokens =
        chunk_checkpoints.empty() ? 0 : chunk_checkpoints.back();
    const std::size_t warmup_runs =
        std::getenv("QVAC_GRID_PROFILE_WARMUP") != nullptr ? 1 : 0;
    const auto expected_hit = [&](std::size_t run) -> std::int64_t {
      if (run == 0)
        return 0;
      if (run == 1)
        return first_repeat_hit;
      return branching_checkpoint ? logical - 64 : first_repeat_hit;
    };
    const auto expected_snapshots = [&](std::size_t run) {
      return chunk_checkpoints.size() +
             (run >= 1 && branching_checkpoint ? 1U : 0U);
    };
    bool radix_lifecycle = true;
    for (std::size_t index = 0; index < runs.size(); ++index) {
      const qvac_grid::QwenGenerationResult &current = runs[index];
      const std::size_t run = index + warmup_runs;
      radix_lifecycle =
          radix_lifecycle && current.radix_cache_enabled == radix_enabled &&
          current.radix_prefix_tokens == expected_hit(run) &&
          current.radix_cache_hit == (expected_hit(run) != 0) &&
          current.radix_cached_tokens == tree_tokens &&
          current.radix_snapshot_count == expected_snapshots(run);
    }
    const bool radix_prefix_cache = radix_lifecycle && outputs_consistent;
    const std::int64_t cached_pages = tree_tokens / 64;
    // A riding request's own KV pages: its sequence without the newest
    // token, past what the radix tree holds.
    const auto riding_pages = [&](const qvac_grid::QwenGenerationResult &current) -> std::int64_t {
      if (!riding(current)) return 0;
      const auto kv_tokens = static_cast<std::int64_t>(
          current.prompt_token_ids.size() + current.output_token_ids.size()) - 1;
      return (kv_tokens + 63) / 64 - cached_pages;
    };
    const bool paged_kv_pool = std::all_of(
        runs.begin(), runs.end(),
        [&](const qvac_grid::QwenGenerationResult &current) {
          return current.kv_page_size == 64 &&
                 current.kv_page_count == result.kv_page_count &&
                 current.kv_page_count * current.kv_page_size > capacity &&
                 (!explicit_max_total ||
                  current.kv_page_count ==
                      requested_max_total / current.kv_page_size) &&
                 current.kv_available_pages_after ==
                     current.kv_page_count - cached_pages - riding_pages(current);
        });
    // A riding request holds its working slot and, with the radix cache, its
    // two ping-pong checkpoint slots.
    const auto riding_mamba_slots = [&](const qvac_grid::QwenGenerationResult &current) {
      return riding(current) ? (radix_enabled ? 3 : 1) : 0;
    };
    const bool mamba_state_pool = std::all_of(
        runs.begin(), runs.end(),
        [&](const qvac_grid::QwenGenerationResult &current) {
          return current.mamba_state_slot >= 0 &&
                 current.mamba_state_slot < current.mamba_state_capacity &&
                 current.mamba_state_capacity == result.mamba_state_capacity &&
                 current.mamba_state_capacity > 0 &&
                 (!explicit_mamba_slots ||
                  current.mamba_state_capacity == requested_mamba_slots) &&
                 current.mamba_state_available_after ==
                     current.mamba_state_capacity -
                         static_cast<std::int64_t>(
                             current.radix_snapshot_count) -
                         riding_mamba_slots(current);
        });
    bool request_slot_reused = true;
    for (std::size_t index = 1; index < runs.size(); ++index) {
      request_slot_reused =
          request_slot_reused &&
          runs[index].request_slot == runs[index - 1].request_slot &&
          runs[index].request_generation > runs[index - 1].request_generation;
    }

    bool sampled_graph = true;
    bool repetition_penalty_graph = true;
    bool mixed_eager = true;
    std::uint64_t pre_concurrent_timed_decode_tokens =
        result.timed_decode_tokens;
    std::uint64_t pre_concurrent_decode_tokens_batch_ge_2 =
        result.decode_tokens_batch_ge_2;
    if (std::getenv("QVAC_GRID_STAGE13_GRAPH_TESTS") != nullptr) {
      qvac_grid::QwenSamplingParameters sampled;
      sampled.temperature = 1.0F;
      sampled.top_k = 2;
      sampled.top_p = 1.0F;
      sampled.repetition_penalty = 1.0F;
      sampled.ignore_eos = true;
      const auto sampled_result =
          generation.generate_token_ids(prompt_ids, 2, sampled);
      sampled_graph = sampled_result.cuda_graph_used;

      auto penalized = qvac_grid::QwenSamplingParameters::greedy();
      penalized.repetition_penalty = 1.1F;
      penalized.ignore_eos = true;
      const auto penalized_result =
          generation.generate_token_ids(prompt_ids, 2, penalized);
      repetition_penalty_graph = penalized_result.cuda_graph_used;

      while (generation.poll_event()) {
      }
      qvac_grid::QwenGenerationRequest leader;
      leader.request_id = "stage13-mixed-leader";
      leader.prompt_token_ids = prompt_ids;
      leader.max_new_tokens = 16;
      leader.sampling = qvac_grid::QwenSamplingParameters::greedy();
      leader.sampling.ignore_eos = true;
      // Observed at its first output (prefill): only a streaming request
      // reports every step.
      leader.stream = true;
      const std::string leader_id =
          generation.submit_token_ids(std::move(leader));
      bool observed_leader_prefill = false;
      while (!observed_leader_prefill) {
        const auto event = generation.wait_event(std::chrono::seconds(30));
        if (!event)
          throw std::runtime_error("mixed test timed out before prefill");
        observed_leader_prefill = event->request_id == leader_id;
      }
      qvac_grid::QwenGenerationRequest newcomer;
      newcomer.request_id = "stage13-mixed-newcomer";
      newcomer.prompt_token_ids = prompt_ids;
      newcomer.max_new_tokens = 2;
      newcomer.sampling = qvac_grid::QwenSamplingParameters::greedy();
      newcomer.sampling.ignore_eos = true;
      const std::string newcomer_id =
          generation.submit_token_ids(std::move(newcomer));
      const auto leader_result = generation.wait(leader_id);
      const auto newcomer_result = generation.wait(newcomer_id);
      mixed_eager = std::max(leader_result.mixed_batch_size,
                             newcomer_result.mixed_batch_size) >= 2 &&
                    !leader_result.concurrent_batch_cuda_graph_used &&
                    !newcomer_result.concurrent_batch_cuda_graph_used;
      pre_concurrent_timed_decode_tokens =
          std::max(leader_result.timed_decode_tokens,
                   newcomer_result.timed_decode_tokens);
      pre_concurrent_decode_tokens_batch_ge_2 =
          std::max(leader_result.decode_tokens_batch_ge_2,
                   newcomer_result.decode_tokens_batch_ge_2);
    }

    while (generation.poll_event()) {
    }
    const std::size_t concurrent_requests =
        std::getenv("QVAC_GRID_CONCURRENT_REQUESTS")
            ? std::stoull(std::getenv("QVAC_GRID_CONCURRENT_REQUESTS"))
            : 2;
    if (concurrent_requests < 2 ||
        concurrent_requests > result.request_pool_capacity) {
      throw std::invalid_argument(
          "QVAC_GRID_CONCURRENT_REQUESTS must be between 2 and the request-pool "
          "capacity");
    }
    std::vector<std::string> batch_request_ids;
    std::vector<qvac_grid::QwenGenerationRequest> batch_requests(concurrent_requests);
    const bool heterogeneous_prefill =
        std::getenv("QVAC_GRID_HETEROGENEOUS_PREFILL") != nullptr;
    std::size_t concurrent_prompt_tokens = 0;
    batch_request_ids.reserve(concurrent_requests);
    for (std::size_t index = 0; index < concurrent_requests; ++index) {
      auto &request = batch_requests[index];
      request.request_id = "stage13-batch-" + std::to_string(index);
      batch_request_ids.push_back(request.request_id);
      const std::size_t shrink =
          heterogeneous_prefill
              ? index * std::max<std::size_t>(1, prompt_ids.size() /
                                                     (2 * concurrent_requests))
              : 0;
      request.prompt_token_ids.assign(
          std::max<std::size_t>(1, prompt_ids.size() - shrink),
          prompt_ids.front());
      concurrent_prompt_tokens += request.prompt_token_ids.size();
      request.max_new_tokens = max_new_tokens;
      request.sampling = benchmark_sampling;
      request.stream = true;
    }
    const auto batch_started = std::chrono::steady_clock::now();
    const auto batch_results =
        generation.generate_batch(std::move(batch_requests));
    const double concurrent_batch_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                      batch_started)
            .count();
    std::size_t concurrent_generated_tokens = 0;
    std::vector<double> concurrent_queue_seconds;
    std::vector<double> concurrent_ttft_seconds;
    std::vector<double> concurrent_itl_seconds;
    concurrent_queue_seconds.reserve(batch_results.size());
    concurrent_ttft_seconds.reserve(batch_results.size());
    concurrent_itl_seconds.reserve(batch_results.size());
    for (const auto &batch_result : batch_results) {
      concurrent_generated_tokens += batch_result.output_token_ids.size();
      concurrent_queue_seconds.push_back(batch_result.queue_seconds);
      concurrent_ttft_seconds.push_back(batch_result.ttft_seconds);
      concurrent_itl_seconds.push_back(
          batch_result.inter_token_latency_seconds);
    }
    // Greedy decoding of the serial run's prompt: each concurrent request
    // must produce the serial run's tokens (greedy decoding continues [9419]
    // with [11, ...], not with the prompt token). Heterogeneous prompts have no
    // serial reference, so only their length and finish reason are checked.
    auto concurrent_tokens_expected =
        [&](const qvac_grid::QwenGenerationResult &current) {
          if (heterogeneous_prefill)
            return true;
          const std::size_t compared = std::min(
              current.output_token_ids.size(), result.output_token_ids.size());
          return compared > 0 &&
                 std::equal(current.output_token_ids.begin(),
                            current.output_token_ids.begin() + compared,
                            result.output_token_ids.begin());
        };
    for (std::size_t index = 0; index < batch_results.size(); ++index) {
      const auto &batch_result = batch_results[index];
      std::cout << "concurrent_request_" << index
                << "_id=" << batch_result.request_id << "\n"
                << "concurrent_request_" << index
                << "_generated_tokens=" << batch_result.output_token_ids.size()
                << "\n"
                << "concurrent_request_" << index << "_tokens_all_expected="
                << (concurrent_tokens_expected(batch_result) ? "true" : "false")
                << "\n"
                << "concurrent_request_" << index << "_finish_kind="
                << (batch_result.finish_reason
                        ? std::to_string(static_cast<int>(
                              batch_result.finish_reason->kind))
                        : "none")
                << "\n"
                << "concurrent_request_" << index << "_finish_message="
                << (batch_result.finish_reason
                        ? batch_result.finish_reason->message
                        : std::string())
                << "\n"
                << "concurrent_request_" << index
                << "_request_slot=" << batch_result.request_slot << "\n"
                << "concurrent_request_" << index
                << "_request_generation=" << batch_result.request_generation
                << "\n"
                << "concurrent_request_" << index
                << "_recurrent_slot=" << batch_result.mamba_state_slot << "\n"
                << "concurrent_request_" << index << "_resources_after="
                << batch_result.request_pool_available_after << ","
                << batch_result.kv_available_pages_after << ","
                << batch_result.mamba_state_available_after << "\n";
    }
    const double concurrent_requests_per_second =
        static_cast<double>(batch_results.size()) / concurrent_batch_seconds;
    const double concurrent_output_tokens_per_second =
        static_cast<double>(concurrent_generated_tokens) /
        concurrent_batch_seconds;
    const double concurrent_total_tokens_per_second =
        static_cast<double>(concurrent_prompt_tokens +
                            concurrent_generated_tokens) /
        concurrent_batch_seconds;
    const double concurrent_median_queue_seconds =
        median(concurrent_queue_seconds);
    const double concurrent_median_ttft_seconds =
        median(concurrent_ttft_seconds);
    const double concurrent_p95_ttft_seconds =
        percentile95(concurrent_ttft_seconds);
    const double concurrent_median_itl_seconds = median(concurrent_itl_seconds);
    const double concurrent_p95_itl_seconds =
        percentile95(concurrent_itl_seconds);
    const double serial_batch_seconds = std::accumulate(
        serial_run_seconds.begin(), serial_run_seconds.end(), 0.0);
    const std::size_t serial_generated_tokens =
        std::accumulate(runs.begin(), runs.end(), std::size_t{0},
                        [](std::size_t total, const auto &current) {
                          return total + current.output_token_ids.size();
                        });
    const std::size_t serial_prompt_tokens = runs.size() * prompt_ids.size();
    const double serial_output_tokens_per_second =
        static_cast<double>(serial_generated_tokens) / serial_batch_seconds;
    const double serial_total_tokens_per_second =
        static_cast<double>(serial_prompt_tokens + serial_generated_tokens) /
        serial_batch_seconds;
    const double serial_vs_concurrent_throughput_ratio =
        concurrent_output_tokens_per_second / serial_output_tokens_per_second;
    const bool concurrent_requests_completed =
        batch_results.size() == concurrent_requests &&
        std::all_of(batch_results.begin(), batch_results.end(),
                    [&](const qvac_grid::QwenGenerationResult &current) {
                      return current.output_token_ids.size() ==
                                 max_new_tokens &&
                             concurrent_tokens_expected(current) &&
                             current.finish_reason &&
                             current.finish_reason->kind ==
                                 qvac_grid::QwenFinishReasonKind::Length;
                    });
    bool ordered_streams = batch_results.size() == concurrent_requests;
    for (std::size_t index = 0; ordered_streams && index < concurrent_requests;
         ++index) {
      ordered_streams =
          batch_results[index].request_id == batch_request_ids[index];
    }
    std::unordered_map<std::string, std::vector<std::uint32_t>>
        observed_streams;
    while (auto event = generation.poll_event()) {
      auto &observed = observed_streams[event->request_id];
      observed.insert(observed.end(), event->output_token_ids.begin(),
                      event->output_token_ids.end());
      ordered_streams =
          ordered_streams && observed == event->accumulated_token_ids;
    }
    for (std::size_t index = 0; ordered_streams && index < concurrent_requests;
         ++index) {
      ordered_streams = observed_streams[batch_request_ids[index]] ==
                        batch_results[index].output_token_ids;
    }
    std::size_t max_observed_batch = 0;
    for (const auto &batch_result : batch_results) {
      max_observed_batch =
          std::max(max_observed_batch, batch_result.max_batch_size);
    }
    const char *graph_env = std::getenv("QVAC_GRID_CUDA_GRAPH");
    const bool batch_graph_expected = graph_env != nullptr &&
                                      std::string_view(graph_env) != "0" &&
                                      std::string_view(graph_env) != "false" &&
                                      std::string_view(graph_env) != "off";
    const bool concurrent_workload_cuda_graph_used =
        std::all_of(batch_results.begin(), batch_results.end(),
                    [](const qvac_grid::QwenGenerationResult &current) {
                      return current.concurrent_batch_cuda_graph_used;
                    });
    const bool scheduler_concurrency =
        concurrent_requests_completed && ordered_streams &&
        concurrent_batch_seconds > 0.0 && max_observed_batch > 1 &&
        max_observed_batch <= concurrent_requests &&
        std::all_of(
            batch_results.begin(), batch_results.end(),
            [batch_graph_expected](const qvac_grid::QwenGenerationResult &current) {
              return current.scheduler_zero_mq && current.plan_consensus &&
                     current.result_consensus &&
                     // Plan digests exist only with the rank checker.
                     current.last_plan_digest.empty() !=
                         qvac_grid::rank_consensus_checker::enabled_by_environment() &&
                     !current.last_result_digest.empty() &&
                     current.concurrent_batch_cuda_graph_used ==
                         batch_graph_expected;
            });

    // An id in flight is rejected (until its result is collected); once
    // collected, the id is free again: a finished request is forgotten.
    bool duplicate_rejected = false;
    {
      qvac_grid::QwenGenerationRequest inflight;
      inflight.request_id = "stage13-duplicate";
      inflight.prompt_token_ids = prompt_ids;
      inflight.max_new_tokens = 1;
      inflight.sampling = qvac_grid::QwenSamplingParameters::greedy();
      const std::string inflight_id = generation.submit_token_ids(inflight);
      try {
        (void)generation.submit_token_ids(inflight);
      } catch (const std::invalid_argument &) {
        duplicate_rejected = true;
      }
      (void)generation.wait(inflight_id);
      duplicate_rejected = duplicate_rejected &&
                           generation.submit_token_ids(inflight) == inflight_id;
      (void)generation.wait(inflight_id);
    }

    qvac_grid::QwenGenerationRequest cancelled;
    cancelled.request_id = "stage13-cancel";
    cancelled.prompt_token_ids = prompt_ids;
    cancelled.max_new_tokens = max_new_tokens;
    cancelled.sampling = qvac_grid::QwenSamplingParameters::greedy();
    const std::string cancelled_id =
        generation.submit_token_ids(std::move(cancelled));
    const bool first_cancel = generation.cancel(cancelled_id);
    const bool second_cancel = generation.disconnect(cancelled_id);
    const auto cancelled_result = generation.wait(cancelled_id);
    const bool targeted_cancellation =
        first_cancel && second_cancel && cancelled_result.finish_reason &&
        cancelled_result.finish_reason->kind ==
            qvac_grid::QwenFinishReasonKind::Abort &&
        cancelled_result.output_token_ids.empty();
    const qvac_grid::QwenGenerationResult &latest_metrics = cancelled_result;
    const std::uint64_t concurrent_timed_decode_tokens =
        batch_results.back().timed_decode_tokens -
        pre_concurrent_timed_decode_tokens;
    const std::uint64_t concurrent_decode_tokens_batch_ge_2 =
        batch_results.back().decode_tokens_batch_ge_2 -
        pre_concurrent_decode_tokens_batch_ge_2;
    const double batched_decode_fraction =
        concurrent_timed_decode_tokens == 0
            ? 0.0
            : static_cast<double>(concurrent_decode_tokens_batch_ge_2) /
                  static_cast<double>(concurrent_timed_decode_tokens);
    const bool authoritative_resource_observations =
        latest_metrics.request_mapping_entries_after == 0 &&
        latest_metrics.request_mapping_cleared &&
        latest_metrics.kv_page_table_entries_after == 0 &&
        latest_metrics.kv_page_table_cleared &&
        latest_metrics.mamba_state_cleared &&
        latest_metrics.radix_lock_count_after == 0 &&
        latest_metrics.radix_locks_cleared &&
        latest_metrics.request_slots_high_watermark <=
            result.request_pool_capacity &&
        latest_metrics.kv_pages_high_watermark <=
            static_cast<std::size_t>(result.kv_page_count) &&
        latest_metrics.kv_tokens_high_watermark ==
            latest_metrics.kv_pages_high_watermark *
                static_cast<std::size_t>(result.kv_page_size) &&
        latest_metrics.recurrent_slots_high_watermark <=
            static_cast<std::size_t>(result.mamba_state_capacity) &&
        latest_metrics.radix_snapshots_high_watermark >=
            latest_metrics.radix_snapshot_count;
    const bool decode_batch_fraction_accepted =
        max_new_tokens <= 1 || batched_decode_fraction >= 0.9;
    const bool packed_multi_request_prefill =
        latest_metrics.prefill_rows_in_packed_calls >= concurrent_requests &&
        latest_metrics.max_prefill_batch_size > 1 &&
        latest_metrics.prefill_forward_calls < latest_metrics.prefill_rows;
    // Every request gave back what it held: a flush, deferred until the
    // scheduler is idle, succeeds only with no request and no radix lock
    // left.
    const bool idle_release = generation.flush_cache(60.0).success;
    const bool no_python = !python_runtime_mapped();
    const std::size_t timed_decode_tokens =
        result.output_token_ids.size() > 1 ? result.output_token_ids.size() - 1
                                           : 0;
    const double decode_tokens_per_second =
        result.decode_seconds > 0.0
            ? static_cast<double>(timed_decode_tokens) / result.decode_seconds
            : 0.0;
    std::vector<double> prefill_rates;
    std::vector<double> decode_rates;
    prefill_rates.reserve(runs.size());
    decode_rates.reserve(runs.size());
    for (const auto &current : runs) {
      prefill_rates.push_back(
          static_cast<double>(current.prompt_token_ids.size()) /
          current.prefill_seconds);
      const std::size_t decode_tokens =
          current.output_token_ids.size() > 1
              ? current.output_token_ids.size() - 1
              : 0;
      decode_rates.push_back(static_cast<double>(decode_tokens) /
                             current.decode_seconds);
    }
    std::cout << "component=qwen_generation\n"
              << "layers=" << layers << "\n"
              << "devices=" << device_count << "\n"
              << "worker_processes=" << (worker_processes ? "true" : "false")
              << "\n"
              << "spawned_before_cuda="
              << (generation.spawned_before_cuda() ? "true" : "false")
              << "\nworker_python_runtime_mapped="
              << (generation.workers_python_free() ? "false" : "true")
              << "\nworker_pids=";
    for (std::size_t index = 0; index < worker_pids.size(); ++index) {
      if (index != 0)
        std::cout << ',';
      std::cout << worker_pids[index];
    }
    std::cout << "\n"
              << "prompt_tokens=" << result.prompt_token_ids.size() << "\n"
              << "output_token=" << result.output_token_ids.front() << "\n"
              << "generated_tokens=" << result.output_token_ids.size() << "\n"
              << "output_tokens=";
    const std::size_t printed_tokens =
        std::min<std::size_t>(32, result.output_token_ids.size());
    for (std::size_t index = 0; index < printed_tokens; ++index) {
      if (index != 0)
        std::cout << ',';
      std::cout << result.output_token_ids[index];
    }
    if (printed_tokens < result.output_token_ids.size())
      std::cout << ",...";
    std::cout << "\n"
              << "output_tokens_all_equal="
              << (outputs_all_equal ? "true" : "false") << "\n"
              << "output_tokens_consistent="
              << (outputs_consistent ? "true" : "false") << "\n"
              << "queue_seconds=" << result.queue_seconds << "\n"
              << "prefill_seconds=" << result.prefill_seconds << "\n"
              << "decode_seconds=" << result.decode_seconds << "\n"
              << "ttft_seconds=" << result.ttft_seconds << "\n"
              << "inter_token_latency_seconds="
              << result.inter_token_latency_seconds << "\n"
              << "makespan_seconds=" << result.makespan_seconds << "\n"
              << "timed_decode_tokens=" << timed_decode_tokens << "\n"
              << "decode_tokens_per_second=" << decode_tokens_per_second << "\n"
              << "benchmark_repeats=" << benchmark_repeats << "\n"
              << "prefill_tokens_per_second_runs=";
    for (std::size_t index = 0; index < prefill_rates.size(); ++index) {
      if (index != 0)
        std::cout << ',';
      std::cout << prefill_rates[index];
    }
    std::cout << "\nmedian_prefill_tokens_per_second=" << median(prefill_rates)
              << "\ndecode_tokens_per_second_runs=";
    for (std::size_t index = 0; index < decode_rates.size(); ++index) {
      if (index != 0)
        std::cout << ',';
      std::cout << decode_rates[index];
    }
    std::cout << "\nqueue_seconds_runs=";
    for (std::size_t index = 0; index < runs.size(); ++index) {
      if (index != 0)
        std::cout << ',';
      std::cout << runs[index].queue_seconds;
    }
    std::cout << "\nttft_seconds_runs=";
    for (std::size_t index = 0; index < runs.size(); ++index) {
      if (index != 0)
        std::cout << ',';
      std::cout << runs[index].ttft_seconds;
    }
    std::cout << "\ninter_token_latency_seconds_runs=";
    for (std::size_t index = 0; index < runs.size(); ++index) {
      if (index != 0)
        std::cout << ',';
      std::cout << runs[index].inter_token_latency_seconds;
    }
    std::cout << "\nmakespan_seconds_runs=";
    for (std::size_t index = 0; index < runs.size(); ++index) {
      if (index != 0)
        std::cout << ',';
      std::cout << runs[index].makespan_seconds;
    }
    std::cout
        << "\nmedian_decode_tokens_per_second=" << median(decode_rates) << "\n"
        << "request_pool=" << (request_pool ? "true" : "false")
        << "\nrequest_pool_capacity=" << result.request_pool_capacity
        << "\nrequest_pool_available_after="
        << result.request_pool_available_after << "\nrequest_mapping_cleared="
        << (result.request_mapping_cleared ? "true" : "false")
        << "\nrequest_mapping_entries_after="
        << result.request_mapping_entries_after
        << "\nrequest_slot=" << result.request_slot
        << "\nrequest_generation=" << result.request_generation
        << "\nrequest_slot_reused=" << (request_slot_reused ? "true" : "false")
        << "\n"
        << "paged_kv_pool=" << (paged_kv_pool ? "true" : "false")
        << "\nkv_page_size=" << result.kv_page_size
        << "\nkv_page_count=" << result.kv_page_count
        << "\nkv_available_pages_after=" << result.kv_available_pages_after
        << "\nkv_page_table_entries_after="
        << result.kv_page_table_entries_after << "\nkv_page_table_cleared="
        << (result.kv_page_table_cleared ? "true" : "false") << "\n"
        << "mamba_state_pool=" << (mamba_state_pool ? "true" : "false")
        << "\nmamba_state_slot=" << result.mamba_state_slot
        << "\nmamba_state_capacity=" << result.mamba_state_capacity
        << "\nmamba_state_available_after="
        << result.mamba_state_available_after << "\nmamba_state_cleared="
        << (result.mamba_state_cleared ? "true" : "false") << "\n"
        << "radix_prefix_cache=" << (radix_prefix_cache ? "true" : "false")
        << "\nradix_cache_enabled="
        << (result.radix_cache_enabled ? "true" : "false")
        << "\nradix_cache_hit=" << (result.radix_cache_hit ? "true" : "false")
        << "\nradix_prefix_tokens=" << result.radix_prefix_tokens
        << "\nradix_cached_tokens=" << result.radix_cached_tokens
        << "\nradix_snapshot_count=" << result.radix_snapshot_count
        << "\nradix_splits=" << result.radix_splits
        << "\nradix_evictions=" << result.radix_evictions
        << "\nradix_lock_count_after=" << latest_metrics.radix_lock_count_after
        << "\nradix_locks_cleared="
        << (latest_metrics.radix_locks_cleared ? "true" : "false") << "\n"
        << "cuda_graph_used=" << (result.cuda_graph_used ? "true" : "false")
        << "\ncuda_graph_used_this_epoch="
        << (result.cuda_graph_used_this_epoch ? "true" : "false")
        << "\ncuda_graph_captured_this_epoch="
        << (result.cuda_graph_captured_this_epoch ? "true" : "false")
        << "\ncuda_graph_nodes=" << result.cuda_graph_nodes
        << "\ncuda_graph_node_scope=per_rank"
        << "\ncuda_graph_capture_count=" << result.cuda_graph_capture_count
        << "\ncuda_graph_replay_count=" << result.cuda_graph_replay_count
        << "\nflashinfer_allreduce_enabled="
        << (result.flashinfer_allreduce_enabled ? "true" : "false")
        << "\nflashinfer_allreduce_calls=" << result.flashinfer_allreduce_calls
        << "\nconcurrent_batch_cuda_graph_used="
        << (result.concurrent_batch_cuda_graph_used ? "true" : "false")
        << "\nconcurrent_workload_cuda_graph_used="
        << (concurrent_workload_cuda_graph_used ? "true" : "false")
        << "\nsampled_graph=" << (sampled_graph ? "true" : "false")
        << "\nrepetition_penalty_graph="
        << (repetition_penalty_graph ? "true" : "false")
        << "\nmixed_eager=" << (mixed_eager ? "true" : "false") << "\n"
        << "scheduler_zero_mq=" << (result.scheduler_zero_mq ? "true" : "false")
        << "\nscheduler_concurrency="
        << (scheduler_concurrency ? "true" : "false")
        << "\nordered_streams=" << (ordered_streams ? "true" : "false")
        << "\ntargeted_cancellation="
        << (targeted_cancellation ? "true" : "false")
        << "\nduplicate_request_rejected="
        << (duplicate_rejected ? "true" : "false")
        << "\nplan_consensus=" << (result.plan_consensus ? "true" : "false")
        << "\nresult_consensus=" << (result.result_consensus ? "true" : "false")
        << "\nconcurrent_requests=" << concurrent_requests
        << "\nheterogeneous_prefill="
        << (heterogeneous_prefill ? "true" : "false")
        << "\nconcurrent_requests_completed="
        << (concurrent_requests_completed ? "true" : "false")
        << "\nconcurrent_prompt_tokens=" << concurrent_prompt_tokens
        << "\nconcurrent_generated_tokens=" << concurrent_generated_tokens
        << "\nconcurrent_batch_seconds=" << concurrent_batch_seconds
        << "\nconcurrent_makespan_seconds=" << concurrent_batch_seconds
        << "\nconcurrent_requests_per_second=" << concurrent_requests_per_second
        << "\nconcurrent_output_tokens_per_second="
        << concurrent_output_tokens_per_second
        << "\nconcurrent_total_tokens_per_second="
        << concurrent_total_tokens_per_second
        << "\nserial_batch_seconds=" << serial_batch_seconds
        << "\nserial_output_tokens_per_second="
        << serial_output_tokens_per_second
        << "\nserial_total_tokens_per_second=" << serial_total_tokens_per_second
        << "\nserial_vs_concurrent_throughput_ratio="
        << serial_vs_concurrent_throughput_ratio
        << "\nconcurrent_median_queue_seconds="
        << concurrent_median_queue_seconds
        << "\nconcurrent_median_ttft_seconds=" << concurrent_median_ttft_seconds
        << "\nconcurrent_p95_ttft_seconds=" << concurrent_p95_ttft_seconds
        << "\nconcurrent_median_itl_seconds=" << concurrent_median_itl_seconds
        << "\nconcurrent_p95_itl_seconds=" << concurrent_p95_itl_seconds
        << "\nmax_batch_size=" << max_observed_batch
        << "\nbatch_size_histogram=";
    for (std::size_t index = 0;
         index < latest_metrics.batch_size_histogram.size(); ++index) {
      if (index != 0)
        std::cout << ',';
      std::cout << latest_metrics.batch_size_histogram[index];
    }
    std::cout
        << "\ntimed_decode_tokens=" << latest_metrics.timed_decode_tokens
        << "\ndecode_tokens_batch_ge_2="
        << latest_metrics.decode_tokens_batch_ge_2
        << "\nprefill_forward_calls=" << latest_metrics.prefill_forward_calls
        << "\nprefill_rows=" << latest_metrics.prefill_rows
        << "\nprefill_input_tokens=" << latest_metrics.prefill_input_tokens
        << "\nprefill_rows_in_packed_calls="
        << latest_metrics.prefill_rows_in_packed_calls
        << "\nmax_prefill_batch_size=" << latest_metrics.max_prefill_batch_size
        << "\npacked_multi_request_prefill="
        << (packed_multi_request_prefill ? "true" : "false")
        << "\nmixed_epochs=" << latest_metrics.mixed_epochs
        << "\nmixed_prefill_rows=" << latest_metrics.mixed_prefill_rows
        << "\nmixed_decode_rows=" << latest_metrics.mixed_decode_rows
        << "\nconcurrent_timed_decode_tokens=" << concurrent_timed_decode_tokens
        << "\nconcurrent_decode_tokens_batch_ge_2="
        << concurrent_decode_tokens_batch_ge_2
        << "\nbatched_decode_fraction=" << batched_decode_fraction
        << "\npreemption_count=" << latest_metrics.preemption_count
        << "\nprefix_cache_hit_count=" << latest_metrics.prefix_cache_hit_count
        << "\nrequest_slots_high_watermark="
        << latest_metrics.request_slots_high_watermark
        << "\nkv_pages_high_watermark="
        << latest_metrics.kv_pages_high_watermark
        << "\nkv_tokens_high_watermark="
        << latest_metrics.kv_tokens_high_watermark
        << "\nrecurrent_slots_high_watermark="
        << latest_metrics.recurrent_slots_high_watermark
        << "\nradix_locks_high_watermark="
        << latest_metrics.radix_locks_high_watermark
        << "\nradix_snapshots_high_watermark="
        << latest_metrics.radix_snapshots_high_watermark
        << "\nauthoritative_resource_observations="
        << (authoritative_resource_observations ? "true" : "false")
        << "\ndecode_batch_fraction_accepted="
        << (decode_batch_fraction_accepted ? "true" : "false")
        << "\nidle_release=" << (idle_release ? "true" : "false") << "\n"
        << "python_runtime_mapped=" << (no_python ? "false" : "true") << "\n";
    return tokenized && generated && no_python && worker_processes &&
                   request_pool && request_slot_reused && paged_kv_pool &&
                   mamba_state_pool && radix_prefix_cache &&
                   scheduler_concurrency && targeted_cancellation &&
                   duplicate_rejected && authoritative_resource_observations &&
                   decode_batch_fraction_accepted &&
                   packed_multi_request_prefill && idle_release
               ? 0
               : 3;
  } catch (const std::exception &error) {
    std::cerr << error.what() << "\n";
    return 4;
  }
}
