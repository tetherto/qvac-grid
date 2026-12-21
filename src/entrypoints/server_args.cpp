#include "qvac_grid/entrypoints/server_args.h"
#include "qvac_grid/entrypoints/http_json.h"
#include "qvac_grid/layers/engram_config.h"
#include "qvac_grid/model_executor/decode_graph_schedule.h"
#include "qvac_grid/constrained/grammar_backend_name.h"
#include <algorithm>
#include <arpa/inet.h>
#include <charconv>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <unordered_set>

extern char** environ;

namespace qvac_grid {
namespace {
void print_usage(const char *program, std::ostream &output) {
  output << "usage: " << program
         << " --model MODEL --artifacts ARTIFACTS [--host IPV4] [--port PORT]"
            " [--max-connections N] [--tp-size N] [--base-gpu-id N] [--context-length N]"
            " [--ep-size N] [--dp-size N] [--attn-dp-size N] [--pp-size N] [--cp-size N]"
            " [--load-balance-method {auto,round_robin,follow_bootstrap_room,total_requests,total_tokens}]"
            " [--enable-dp-attention-local-control-broadcast] [--enable-dp-lm-head]"
            " [--max-total-tokens N] [--max-running-requests N]"
            " [--max-prefill-tokens N] [--chunked-prefill-size N]"
            " [--mem-fraction-static F] [--engram-config JSON]"
            " [--enable-decoder-swa-bounded-replay | --no-enable-decoder-swa-bounded-replay]"
            " [--disable-model-defaults] [--model-defaults-dir DIR]"
            " [--enable-fused-indexer-prefill | --disable-fused-indexer-prefill]"
            " [--enable-fused-hc-up-mix | --disable-fused-hc-up-mix]"
            " [--enable-fused-hc-combine-gate | --disable-fused-hc-combine-gate]"
            " [--enable-split-k-qsa-decode | --disable-split-k-qsa-decode]"
            " [--enable-tbo-fused-moe-finalize | --disable-tbo-fused-moe-finalize]"
            " [--moe-layout-prefill-switch-tokens N]"
            " [--enable-two-batch-overlap | --disable-two-batch-overlap]"
            " [--disable-cuda-graph] [--disable-decode-cuda-graph] [--disable-prefill-cuda-graph]"
            " [--disable-cuda-graph-padding] [--disable-custom-all-reduce] [--enable-torch-symm-mem]"
            " [--enforce-disable-flashinfer-allreduce-fusion]"
            " [--cuda-graph-bs-decode N [N ...]] [--cuda-graph-max-bs-decode N] [--cuda-graph-bs-prefill N [N ...]]"
            " [--cuda-graph-max-bs-prefill N] [--cuda-graph-backend-prefill {breakable,disabled}]"
            " [--swa-full-tokens-ratio F] [--trust-remote-code] [--language-model-only]"
            " [--max-queued-requests N] [--max-http-requests N]"
            " [--schedule-policy {lpm,random,fcfs,dfs-weight,lof,priority,routing-key,hrrn}]"
            " [--retraction-policy {length,priority}] [--prefill-max-requests N]"
            " [--num-continuous-decode-steps N] [--default-priority-value N]"
            " [--disable-overlap-schedule]"
            " [--enable-priority-scheduling] [--disable-priority-preemption]"
            " [--schedule-low-priority-values-first]"
            " [--schedule-conservativeness F] [--enable-mixed-chunk]"
            " [--enable-exact-chunk-fill] [--disable-overlap-after-prefill]"
            " [--prefill-decode-interval N]"
            " [--enable-prefill-delayer | --disable-prefill-delayer]"
            " [--prefill-delayer-max-delay-passes N]"
            " [--prefill-delayer-token-usage-low-watermark F]"
            " [--prefill-delayer-queue-min-ratio F] [--prefill-delayer-max-delay-ms F]"
            " [--prefill-delayer-max-wait-ms F] [--prefill-delayer-lone-wait-ms F]"
            " [--priority-scheduling-preemption-threshold N]"
            " [--max-request-bytes N] [--max-batch-reqs-per-http-req N]"
            " [--api-key KEY] [--admin-api-key KEY]"
            " [--cors-allow-origin ORIGIN] [--queue-timeout SECONDS] [--watchdog-timeout SECONDS]"
            " [--request-timeout SECONDS]"
            " [--stream-idle-timeout SECONDS]"
            " [--speculative-algorithm EAGLE|NEXTN|NGRAM|dspark|DFLASH|none]"
            " [--speculative-num-steps N] [--speculative-eagle-topk N]"
            " [--speculative-num-draft-tokens N]"
            " [--speculative-dflash-block-size N]"
            " [--speculative-draft-window-size N] [--speculative-draft-sink-size N]"
            " [--speculative-use-block-verification] [--speculative-use-rejection-sampling]"
            " [--speculative-draft-attention-backend NAME]"
            " [--speculative-draft-kv-cache-dtype auto|fp8_e5m2|fp8_e4m3|bf16|bfloat16]"
            " [--speculative-ngram-min-bfs-breadth N] [--speculative-ngram-max-bfs-breadth N]"
            " [--speculative-ngram-match-type BFS|PROB] [--speculative-ngram-max-trie-depth N]"
            " [--speculative-ngram-capacity N] [--speculative-ngram-external-corpus-path FILE.jsonl]"
            " [--speculative-ngram-external-sam-budget N] [--speculative-ngram-external-corpus-max-tokens N]"
            " [--speculative-adaptive] [--speculative-adaptive-config FILE.json]"
            " [--speculative-adaptive-policy acceptance|cost]"
            " [--speculative-draft-model-path PATH]"
            " [--speculative-moe-runner-backend NAME]"
            " [--served-model-name NAME] [--sampling-defaults model|openai]"
            " [--random-seed N] [--sampling-backend flashinfer|pytorch]"
            " [--disable-radix-cache] [--enable-cache-report] [--enable-metrics]"
            " [--enable-hierarchical-cache|--enable-hicache]"
            " [--hicache-host-memory-mode cache|buffer_only] [--hicache-ratio F] [--hicache-size GB]"
            " [--hicache-host-memory-fraction F] [--hicache-write-policy POLICY]"
            " [--hicache-io-backend BACKEND] [--hicache-mem-layout LAYOUT]"
            " [--hicache-storage-backend BACKEND] [--hicache-storage-prefetch-policy POLICY]"
            " [--hicache-storage-backend-extra-config CONFIG]"
            " [--hicache-storage-prefetch-retry-poll-interval N]"
            " [--hicache-storage-prefetch-retry-max-attempts N]"
            " [--hicache-storage-key-scheme rank-suffix|unified]"
            " [--hicache-storage-head-partition N] [--hicache-storage-layer-partition N]"
            " [--file-storage-path PATH]"
            " [--skip-server-warmup] [--enable-deterministic-inference]"
            " [--grammar-backend xgrammar] [--reasoning-parser NAME] [--tool-call-parser NAME]"
            " [--chat-template FILE.jinja] [--default-chat-template-kwargs JSON]"
            " [--kv-cache-dtype DTYPE] [--page-size N]"
            " [--attention-backend NAME] [--prefill-attention-backend NAME]"
            " [--decode-attention-backend NAME] [--linear-attn-backend NAME]"
            " [--linear-attn-decode-backend NAME] [--linear-attn-verify-backend triton|flashinfer|nv_cutedsl] [--linear-attn-prefill-backend NAME]"
            " [--mamba-ssm-dtype DTYPE] [--mamba-full-memory-ratio F]"
            " [--mamba-radix-cache-strategy NAME] [--mamba-track-interval N]"
            " [--hybrid-cache-checkpoints-level 2|3]"
            " [--max-mamba-cache-size N] [--enable-linear-replayssm-spec] [--linear-replayssm-cache-len N]"
            " [--fp4-gemm-backend NAME] [--fp8-gemm-backend NAME] [--bf16-gemm-backend NAME] [--moe-runner-backend NAME]"
            " [--quantization NAME]"
            " [--kernel-bundle DIR | --kernel-bundle-record-dir DIR] [--kernel-bundle-install-root DIR]"
            " [--triton-compile-python PATH]"
            " [--triton-compile-sglang-source DIR] [--triton-compile-cache-dir DIR]\n\n"
            "--model-path is accepted for --model. Kernel and cache flags "
            "(--kv-cache-dtype ... --quantization) default to the value "
            "resolved for the checkpoint; a value the "
            "model's native runtime does not implement is rejected at "
            "startup, never ignored. --chat-template selects a .jinja file.\n"
            "--trust-remote-code is recorded but inert: native checkpoint loading "
            "never executes remote code. --cache-policy radix|none and "
            "--cuda-graph-batch-sizes CSV are compatibility aliases for "
            "--disable-radix-cache and --cuda-graph-bs-decode.\n"
            "Packages ship no FlashInfer, Triton, TileLang or CuTe DSL kernels: a Python "
            "sidecar compiles them on first use with the build's pinned "
            "releases and SGLang kernel sources; --triton-compile-* override "
            "the interpreter, the source tree and the compile cache "
            "directory. --kernel-bundle selects non-CuTe bundle-only lookup; "
            "--kernel-bundle-record-dir records warmup outputs for export. "
            "CuTe DSL always requires its configured sidecar.\n"
            "ARTIFACTS may be the package root containing one target (sm90/) "
            "and registry/, a target directory such as sm90/, or a package "
            "containing manifest.json; with several targets installed, pass "
            "the GPU's target directory. "
            "--max-total-tokens controls the shared KV-cache capacity and must "
            "exceed --context-length. --queue-timeout and --request-timeout "
            "fall back to SGLANG_REQ_WAITING_TIMEOUT and "
            "SGLANG_REQ_RUNNING_TIMEOUT. Zero disables a timeout.\n"
            "--tp-size defaults to 1; an unsupported package topology is "
            "rejected. --max-running-requests defaults to 256, "
            "capped by the cache pools; --chunked-prefill-size 0 selects the "
            "per-GPU default and -1 disables chunking; "
            "--schedule-conservativeness (1.0), --enable-mixed-chunk (off) "
            "and --priority-scheduling-preemption-threshold (10) show their "
            "defaults. --prefill-decode-interval N defers the next "
            "prefill for N decode rounds (default 0; no deferral). "
            "--enable-exact-chunk-fill charges prefill budgets raw extend "
            "tokens instead of page-rounded ones (off). "
            "--disable-overlap-after-prefill returns a prefill's first tokens "
            "before the next batch launches (also "
            "SGLANG_DISABLE_OVERLAP_AFTER_PREFILL; off). "
            "--enable-prefill-delayer (speculative decoding with attention DP) "
            "holds back a prefill only some ranks could run, for up to "
            "--prefill-delayer-max-delay-passes scheduling passes (30) and "
            "--prefill-delayer-max-wait-ms milliseconds (unset), so the "
            "ranks prefill together; --disable-prefill-delayer turns a "
            "model default off.\n"
            "--speculative-algorithm DFLASH runs an external block-diffusion draft "
            "(--speculative-draft-model-path) on families that support it; the "
            "draft attention backend must resolve to fa3 or flashinfer, and the "
            "compact draft window and draft KV ring are rejected.\n"
            "--speculative-algorithm dspark runs the DSpark draft of families "
            "that ship one (a checkpoint-pinned draft block size is honored, "
            "the default verify width is checkpoint dspark_block_size + 1; --speculative-num-draft-tokens overrides it). "
            "--speculative-algorithm EAGLE (or NEXTN) runs the "
            "checkpoint's MTP draft for families that ship one; steps, topk and "
            "draft tokens default to 3, 1 and 4 and --max-running-requests to 48. "
            "The default and --speculative-algorithm "
            "none run ordinary target-only decode. --speculative-adaptive adjusts "
            "the EAGLE chain's steps per batch size from acceptance (built-in "
            "defaults, or a JSON file from "
            "--speculative-adaptive-config). --speculative-adaptive-policy cost instead "
            "picks each batch's steps from measured draft/verify/extend graph costs "
            "and the observed acceptance (native extension; requires "
            "--enable-deterministic-inference).\n";
}
std::string parse_choice(std::string_view value, std::string_view option,
                         std::initializer_list<std::string_view> choices) {
  if (std::find(choices.begin(), choices.end(), value) == choices.end())
    throw std::invalid_argument("invalid " + std::string(option) + ": " + std::string(value));
  return std::string(value);
}
double parse_timeout_seconds(std::string_view text, std::string_view label,
                             bool environment_value = false) {
  std::string owned(text);
  std::size_t consumed = 0;
  double value = 0.0;
  try {
    value = std::stod(owned, &consumed);
  } catch (const std::exception &) {
    throw std::invalid_argument(std::string(label) + " is invalid");
  }
  if (consumed != owned.size() || !std::isfinite(value) ||
      (!environment_value && value < 0.0)) {
    throw std::invalid_argument(std::string(label) +
                                " must be a finite non-negative number");
  }
  return value > 0.0 ? value : 0.0;
}
double timeout_from_environment(const char *name) {
  const char *value = std::getenv(name);
  return value == nullptr || *value == '\0'
             ? 0.0
             : parse_timeout_seconds(value, name, true);
}
double parse_fraction(std::string_view text, std::string_view label) {
  std::string owned(text);
  std::size_t consumed = 0;
  double value = 0.0;
  try {
    value = std::stod(owned, &consumed);
  } catch (const std::exception &) {
    throw std::invalid_argument(std::string(label) + " is invalid");
  }
  if (consumed != owned.size() || !std::isfinite(value) || value <= 0.0 ||
      value > 1.0)
    throw std::invalid_argument(std::string(label) + " must be in (0, 1]");
  return value;
}
std::uint32_t parse_unsigned(std::string_view text, std::string_view label,
                             std::uint32_t maximum) {
  std::uint32_t value = 0;
  const auto [end, error] =
      std::from_chars(text.data(), text.data() + text.size(), value);
  if (error != std::errc{} || end != text.data() + text.size() ||
      value > maximum)
    throw std::invalid_argument(std::string(label) + " is invalid");
  return value;
}
std::int64_t parse_signed(std::string_view text, std::string_view label) {
  std::int64_t value = 0;
  const auto [end, error] =
      std::from_chars(text.data(), text.data() + text.size(), value);
  if (error != std::errc{} || end != text.data() + text.size())
    throw std::invalid_argument(std::string(label) + " is invalid");
  return value;
}
// argparse's float fields have no positivity constraint. HiCache's ordered
// resolution and pool construction own semantic bounds, including inactive flags.
double parse_float(std::string_view text, std::string_view label) {
  std::size_t consumed = 0;
  double value;
  try { value = std::stod(std::string(text), &consumed); }
  catch (const std::exception&) {
    throw std::invalid_argument(std::string(label) + " is invalid");
  }
  if (consumed != text.size())
    throw std::invalid_argument(std::string(label) + " is invalid");
  return value;
}
double parse_positive_double(std::string_view text, std::string_view label) {
  std::string owned(text);
  std::size_t consumed = 0;
  double value = 0.0;
  try {
    value = std::stod(owned, &consumed);
  } catch (const std::exception &) {
    throw std::invalid_argument(std::string(label) + " is invalid");
  }
  if (consumed != owned.size() || !std::isfinite(value) || value <= 0.0)
    throw std::invalid_argument(std::string(label) +
                                " must be a positive finite number");
  return value;
}
std::string_view option_value(int &index, int argc, char **argv,
                              std::string_view option) {
  if (++index >= argc)
    throw std::invalid_argument(std::string(option) + " requires a value");
  return argv[index];
}

} // namespace

std::string canonical_server_option(std::string_view option) {
  if (option == "--speculative-draft-model") return "--speculative-draft-model-path";
  if (option == "--ep" || option == "--expert-parallel-size") return "--ep-size";
  if (option == "--tp" || option == "--tensor-parallel-size") return "--tp-size";
  if (option == "--dp" || option == "--data-parallel-size") return "--dp-size";
  if (option == "--attention-data-parallel-size") return "--attn-dp-size";
  if (option == "--disable-fused-indexer-prefill") return "--enable-fused-indexer-prefill";
  if (option == "--disable-fused-hc-up-mix") return "--enable-fused-hc-up-mix";
  if (option == "--disable-fused-hc-combine-gate") return "--enable-fused-hc-combine-gate";
  if (option == "--disable-split-k-qsa-decode") return "--enable-split-k-qsa-decode";
  if (option == "--disable-tbo-fused-moe-finalize") return "--enable-tbo-fused-moe-finalize";
  if (option == "--disable-two-batch-overlap") return "--enable-two-batch-overlap";
  if (option == "--disable-prefill-delayer") return "--enable-prefill-delayer";
  if (option == "--enable-hicache") return "--enable-hierarchical-cache";
  if (option == "--cache-policy") return "--disable-radix-cache";
  if (option == "--mamba-scheduler-strategy") return "--mamba-radix-cache-strategy";
  if (option == "--cuda-graph-batch-sizes") return "--cuda-graph-bs-decode";
  return std::string(option);
}

static ServerArgs parse_server_args_into(int argc, char **argv, ServerArgs result, bool record_explicit) {
  std::string launch_command;
  for (int i = 0; i < argc; ++i) {
    if (i) launch_command += ' ';
    // Quoted as POSIX shlex.join does.
    const std::string_view argument(argv[i]);
    if (!argument.empty() && argument.find_first_not_of(
          "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_@%+=:,./-") == argument.npos)
      launch_command += argument;
    else {
      launch_command += '\'';
      for (char c : argument) launch_command += c == '\'' ? "'\"'\"'" : std::string(1, c);
      launch_command += '\'';
    }
  }
  // argparse accepts both --name value and --name=value.
  std::vector<std::string> tokens;
  for (int i = 0; i < argc; ++i) {
    const std::string token(argv[i]);
    const auto equal = token.find('=');
    if (i && token.starts_with("--") && equal != std::string::npos) {
      tokens.push_back(token.substr(0, equal));
      tokens.push_back(token.substr(equal + 1));
    } else tokens.push_back(token);
  }
  std::vector<char*> pointers;
  for (auto& token : tokens) pointers.push_back(token.data());
  argc = static_cast<int>(pointers.size());
  argv = pointers.data();
  if (record_explicit) result.launch_command = std::move(launch_command);
  std::unordered_set<std::string> seen;
  std::vector<std::pair<std::string, std::int64_t>> speculative_numeric_args;
  for (int index = 1; index < argc; ++index) {
    const std::string option(argv[index]);
    if (option == "--help" || option == "-h") {
      print_usage(argv[0], std::cout);
      std::exit(0);
    }
    seen.emplace(option);
    if (record_explicit) {
      result.explicit_server_options.push_back(canonical_server_option(option));
    }
    if (option == "--disable-model-defaults") { result.disable_model_defaults = true; continue; }
    if (option == "--trust-remote-code") { result.trust_remote_code = true; continue; }
    if (option == "--enable-multimodal") { result.enable_multimodal=true; continue; }
    // A boolean flag with a --no- form.
    if (option == "--enable-decoder-swa-bounded-replay") {
      result.enable_decoder_swa_bounded_replay = true; continue;
    }
    if (option == "--no-enable-decoder-swa-bounded-replay") {
      result.enable_decoder_swa_bounded_replay = false; continue;
    }
    if (option == "--language-model-only") { result.language_model_only=true; continue; }
    if (option == "--trust-mm-content-hashes") { result.trust_mm_content_hashes=true; continue; }
    if (option == "--disable-fast-image-processor") { result.disable_fast_image_processor=true; continue; }
    if (option == "--allowed-media-domains") {
      result.allowed_media_domains.clear();
      while(index+1<argc && !std::string_view(argv[index+1]).starts_with("--"))
        result.allowed_media_domains.emplace_back(argv[++index]);
      continue;
    }
    if (option == "--cuda-graph" || option == "--decode-graph-max-bs" ||
        option == "--prefill-graph-buckets")
      throw std::invalid_argument("removed native option: " + option +
          "; CUDA graphs are enabled by default; use --disable-cuda-graph to disable them");
    if (option == "--disable-cuda-graph") {
      result.disable_cuda_graph = true;
      continue;
    }
    if (option == "--disable-prefill-cuda-graph") {
      result.disable_prefill_cuda_graph = true;
      continue;
    }
    if (option == "--disable-decode-cuda-graph") {
      result.disable_decode_cuda_graph = true;
      continue;
    }
    if (option == "--disable-cuda-graph-padding") {
      result.disable_cuda_graph_padding = true;
      continue;
    }
    if (option == "--disable-custom-all-reduce") {
      result.disable_custom_all_reduce = true;
      continue;
    }
    if (option == "--enable-torch-symm-mem") {
      result.enable_torch_symm_mem = true;
      continue;
    }
    if (option == "--enforce-disable-flashinfer-allreduce-fusion") {
      result.enforce_disable_flashinfer_allreduce_fusion = true;
      continue;
    }
    if (option == "--enable-linear-replayssm") {
      result.enable_linear_replayssm = true;
      continue;
    }
    if (option == "--enable-linear-replayssm-spec") {
      result.enable_linear_replayssm_spec = true;
      continue;
    }
    if (option == "--disable-overlap-schedule") {
      result.disable_overlap_schedule = true;
      continue;
    }
    if (option == "--enable-dp-attention") {
      std::cerr << "'--enable-dp-attention' is deprecated and will be removed in a future "
                   "release. Use '--attn-dp-size <dp-size>' instead.\n";
      result.enable_dp_attention = true;
      continue;
    }
    if (option == "--enable-dp-attention-local-control-broadcast") {
      result.enable_dp_attention_local_control_broadcast = true;
      continue;
    }
    if (option == "--enable-tbo-fused-moe-finalize" || option == "--disable-tbo-fused-moe-finalize") {
      result.enable_tbo_fused_moe_finalize = option == "--enable-tbo-fused-moe-finalize";
      continue;
    }
    if (option == "--enable-two-batch-overlap" || option == "--disable-two-batch-overlap") {
      result.enable_two_batch_overlap = option == "--enable-two-batch-overlap";
      continue;
    }
    if (option == "--enable-fused-indexer-prefill" || option == "--disable-fused-indexer-prefill") {
      result.enable_fused_indexer_prefill = option == "--enable-fused-indexer-prefill";
      continue;
    }
    if (option == "--enable-fused-hc-up-mix" || option == "--disable-fused-hc-up-mix") {
      result.enable_fused_hc_up_mix = option == "--enable-fused-hc-up-mix";
      continue;
    }
    if (option == "--enable-fused-hc-combine-gate" || option == "--disable-fused-hc-combine-gate") {
      result.enable_fused_hc_combine_gate = option == "--enable-fused-hc-combine-gate";
      continue;
    }
    if (option == "--enable-split-k-qsa-decode" || option == "--disable-split-k-qsa-decode") {
      result.enable_split_k_qsa_decode = option == "--enable-split-k-qsa-decode";
      continue;
    }
    if (option == "--enable-dp-lm-head") {
      result.enable_dp_lm_head = true;
      continue;
    }
    if (option == "--enable-priority-scheduling") {
      result.enable_priority_scheduling = true;
      continue;
    }
    if (option == "--disable-priority-preemption") {
      result.disable_priority_preemption = true;
      continue;
    }
    if (option == "--schedule-low-priority-values-first") {
      result.schedule_low_priority_values_first = true;
      continue;
    }
    if (option == "--enable-mixed-chunk") {
      result.enable_mixed_chunk = true;
      continue;
    }
    if (option == "--enable-exact-chunk-fill") {
      result.enable_exact_chunk_fill = true;
      continue;
    }
    if (option == "--disable-overlap-after-prefill") {
      result.disable_overlap_after_prefill = true;
      continue;
    }
    if (option == "--enable-prefill-delayer" || option == "--disable-prefill-delayer") {
      result.enable_prefill_delayer = option == "--enable-prefill-delayer";
      continue;
    }
    if (option == "--speculative-adaptive") {
      result.speculative_adaptive = true;
      continue;
    }
    if (option == "--speculative-use-block-verification") {
      result.speculative_use_block_verification = true;
      continue;
    }
    if (option == "--speculative-use-rejection-sampling") {
      result.speculative_use_rejection_sampling = true;
      continue;
    }
    if (option == "--enable-hierarchical-cache" || option == "--enable-hicache") {
      result.enable_hierarchical_cache = true;
      continue;
    }
    if (option == "--disable-radix-cache") {
      result.disable_radix_cache = true;
      continue;
    }
    if (option == "--enable-metrics") {
      result.enable_metrics = true;
      continue;
    }
    if (option == "--enable-cache-report") {
      result.enable_cache_report = true;
      continue;
    }
    if (option == "--skip-server-warmup") {
      result.skip_server_warmup = true;
      continue;
    }
    if (option == "--enable-deterministic-inference") {
      result.enable_deterministic_inference = true;
      continue;
    }
    if (option == "--cuda-graph-bs-decode" || option == "--cuda-graph-bs-prefill") {
      // argparse nargs="+": a repeated option replaces its earlier list.
      std::vector<std::int64_t> sizes;
      do {
        const auto value = option_value(index, argc, argv, option);
        const auto size = parse_unsigned(value, option, std::numeric_limits<std::uint32_t>::max());
        if (size == 0)
          throw std::invalid_argument(option + " batch sizes must be positive");
        sizes.push_back(size);
      } while (index + 1 < argc && !std::string_view(argv[index + 1]).starts_with("--"));
      if (option == "--cuda-graph-bs-prefill")
        result.cuda_graph_bs_prefill = std::move(sizes);
      else
        result.cuda_graph_batch_sizes = format_cuda_graph_batch_sizes(sizes);
      continue;
    }
    const auto value = option_value(index, argc, argv, option);
    if (option == "--model" || option == "--model-path")
      result.model_path = value;
    else if (option == "--served-model-name")
      result.served_model_name = value;
    else if (option == "--file-storage-path")
      result.file_storage_path = value;
    else if (option == "--sampling-defaults") {
      if (value != "model" && value != "openai")
        throw std::invalid_argument("--sampling-defaults must be model or openai");
      result.sampling_defaults = value;
    } else if (option == "--random-seed")
      result.random_seed = static_cast<std::uint64_t>(parse_unsigned(
          value, option, std::numeric_limits<std::uint32_t>::max()));
    else if (option == "--engram-config") {
      // Validate early, but keep the parsed JSON as given; resolution fills
      // omitted keys.
      auto raw = json::parse(value);
      (void)EngramConfig::from_json(raw);
      result.engram_config = std::move(raw);
    }
    else if (option == "--mm-process-config")
      result.mm_process_config=json::parse(value);
    else if (option == "--limit-mm-data-per-request")
      result.limit_mm_data_per_request=json::parse(value);
    else if (option == "--mm-processor-worker-num")
      result.mm_processor_worker_num=parse_unsigned(value,option,std::numeric_limits<std::uint32_t>::max());
    else if (option == "--mm-io-worker-num")
      result.mm_io_worker_num=parse_unsigned(value,option,std::numeric_limits<std::uint32_t>::max());
    else if (option == "--media-url-max-file-size-mb")
      result.media_url_max_file_size_mb=parse_unsigned(value,option,std::numeric_limits<std::uint32_t>::max());
    else if (option == "--mm-preprocess-cache-size-mb")
      result.mm_preprocess_cache_size_mb=parse_unsigned(value,option,std::numeric_limits<std::uint32_t>::max());
    else if (option == "--mm-attention-backend") result.mm_attention_backend=value;
    else if (option == "--image-processor-backend") {
      if(value!="auto" && value!="torchvision" && value!="pil") throw std::invalid_argument("invalid --image-processor-backend");
      result.image_processor_backend=value;
    } else if (option == "--mm-feature-transport") {
      if(value!="cpu" && value!="cuda_ipc" && value!="cuda_vmm") throw std::invalid_argument("invalid --mm-feature-transport");
      result.mm_feature_transport=value;
    } else if (option == "--sampling-backend")
      result.sampling_backend = value;
    else if (option == "--grammar-backend")
      result.grammar_backend = value;
    else if (option == "--reasoning-parser")
      result.reasoning_parser = value;
    else if (option == "--tool-call-parser")
      result.tool_call_parser = value;
    else if (option == "--chat-template")
      result.chat_template = value;
    else if (option == "--default-chat-template-kwargs") {
      if (!json::parse(value).is_object())
        throw std::invalid_argument("--default-chat-template-kwargs must be a JSON object");
      result.default_chat_template_kwargs = value;
    }
    else if (option == "--kv-cache-dtype")
      result.kv_cache_dtype = parse_choice(value, option, {"auto", "bfloat16", "bf16", "float16",
          "fp8_e4m3", "fp8_e5m2", "fp8", "nvfp4", "fp4_mx_block16", "mxfp8"});
    else if (option == "--page-size")
      result.page_size = parse_unsigned(value, option, 1u << 20);
    else if (option == "--attention-backend")
      result.attention_backend = value;
    else if (option == "--prefill-attention-backend")
      result.prefill_attention_backend = value;
    else if (option == "--decode-attention-backend")
      result.decode_attention_backend = value;
    else if (option == "--linear-attn-backend")
      result.linear_attn_backend = value;
    else if (option == "--linear-attn-decode-backend")
      result.linear_attn_decode_backend = value;
    else if (option == "--linear-attn-verify-backend")
      result.linear_attn_verify_backend = value;
    else if (option == "--linear-attn-prefill-backend")
      result.linear_attn_prefill_backend = value;
    else if (option == "--mamba-ssm-dtype")
      result.mamba_ssm_dtype = value;
    else if (option == "--hicache-host-memory-mode")
      result.hicache_host_memory_mode = parse_choice(value, option,
          {"cache", "buffer_only"});
    else if (option == "--hicache-write-policy")
      result.hicache_write_policy = parse_choice(value, option,
          {"write_back", "write_through", "write_through_selective"});
    else if (option == "--hicache-io-backend")
      result.hicache_io_backend = parse_choice(value, option,
          {"direct", "kernel", "kernel_ascend"});
    else if (option == "--hicache-mem-layout")
      result.hicache_mem_layout = parse_choice(value, option,
          {"layer_first", "page_first", "page_first_direct", "page_first_kv_split", "layer_first_kv_split", "page_head", "page_unified"});
    else if (option == "--hicache-storage-backend")
      result.hicache_storage_backend = parse_choice(value, option,
          {"file", "fast_file", "sim", "mooncake", "npu_memcache", "hf3fs", "nixl", "aibrix", "dynamic", "eic", "simm", "mori", "shm", "tensorcast", "seaweedfs"});
    else if (option == "--hicache-storage-prefetch-policy")
      result.hicache_storage_prefetch_policy = parse_choice(value, option,
          {"best_effort", "wait_complete", "timeout"});
    else if (option == "--hicache-storage-key-scheme")
      result.hicache_storage_key_scheme = parse_choice(value, option,
          {"rank-suffix", "unified"});
    else if (option == "--moe-layout-prefill-switch-tokens") {
      const auto tokens = parse_signed(value, option);
      if (tokens < 0)
        throw std::invalid_argument("--moe-layout-prefill-switch-tokens must be nonnegative");
      result.moe_layout_prefill_switch_tokens = tokens;
    } else if (option == "--tbo-token-distribution-threshold") {
      const auto threshold = parse_float(value, option);
      if (!(threshold >= 0 && threshold <= 0.5))
        throw std::invalid_argument("--tbo-token-distribution-threshold must be in [0, 0.5]");
      result.tbo_token_distribution_threshold = threshold;
    } else if (option == "--hicache-ratio")
      result.hicache_ratio = parse_float(value, option);
    else if (option == "--hicache-host-memory-fraction")
      result.hicache_host_memory_fraction = parse_float(value, option);
    else if (option == "--hicache-size")
      result.hicache_size = parse_signed(value, option);
    else if (option == "--hicache-storage-prefetch-retry-poll-interval")
      result.hicache_storage_prefetch_retry_poll_interval = parse_signed(value, option);
    else if (option == "--hicache-storage-prefetch-retry-max-attempts")
      result.hicache_storage_prefetch_retry_max_attempts = parse_signed(value, option);
    else if (option == "--hicache-storage-head-partition")
      result.hicache_storage_head_partition = parse_signed(value, option);
    else if (option == "--hicache-storage-layer-partition")
      result.hicache_storage_layer_partition = parse_signed(value, option);
    else if (option == "--hicache-storage-backend-extra-config")
      result.hicache_storage_backend_extra_config = value;
    else if (option == "--mamba-full-memory-ratio")
      result.mamba_full_memory_ratio = parse_positive_double(value, option);
    else if (option == "--mamba-scheduler-strategy")
      result.mamba_scheduler_strategy = value;
    else if (option == "--mamba-radix-cache-strategy")
      result.mamba_radix_cache_strategy = value;
    else if (option == "--mamba-track-interval")
      result.mamba_track_interval = parse_unsigned(value, option, 1u << 30);
    else if (option == "--hybrid-cache-checkpoints-level")
      result.hybrid_cache_checkpoints_level =
          parse_choice(value, option, {"2", "3"}) == "2" ? 2 : 3;
    else if (option == "--max-mamba-cache-size")
      result.max_mamba_cache_size = parse_unsigned(value, option, 1u << 30);
    else if (option == "--linear-replayssm-cache-len")
      result.linear_replayssm_cache_len = parse_signed(value, option);
    else if (option == "--fp4-gemm-backend")
      result.fp4_gemm_backend = value;
    else if (option == "--fp8-gemm-backend")
      // FP8_GEMM_RUNNER_BACKEND_CHOICES; models reject what they do not port.
      result.fp8_gemm_backend = parse_choice(value, option, {"auto", "deep_gemm",
          "flashinfer_trtllm", "flashinfer_cutlass", "flashinfer_cutedsl",
          "flashinfer_deepgemm", "cutlass", "triton", "aiter"});
    else if (option == "--bf16-gemm-backend") {
      if (value != "auto" && value != "torch" && value != "cutedsl")
        throw std::invalid_argument("--bf16-gemm-backend " + std::string(value) + " has no native implementation");
      result.bf16_gemm_backend = value;
    } else if (option == "--moe-runner-backend")
      result.moe_runner_backend = parse_choice(value, option, {"auto", "marlin", "flashinfer_mxfp4",
          "flashinfer_trtllm", "triton", "deep_gemm", "experimental_sgl_trtllm",
          "flashinfer_trtllm_routed", "flashinfer_cutlass", "flashinfer_cutedsl", "flashinfer_megamoe",
          "cutlass", "aiter", "humming", "humming_adaptive", "experimental_sgl_marlin", "lora_cutedsl", "lora_triton",
          "lora_marlin", "hpc_ops", "megamoe", "intel_xpu"});
    else if (option == "--quantization")
      result.quantization = value;
    else if (option == "--kernel-bundle")
      result.kernel_bundle = value;
    else if (option == "--kernel-bundle-record-dir")
      result.kernel_bundle_record_dir = value;
    else if (option == "--kernel-bundle-install-root") {
      if (!result.kernel_bundle_install_root.empty()) result.kernel_bundle_install_root += ':';
      result.kernel_bundle_install_root += value;
    }
    else if (option == "--triton-compile-python")
      result.triton_compile_python = value;
    else if (option == "--triton-compile-sglang-source")
      result.triton_compile_sglang_source = value;
    else if (option == "--triton-compile-cache-dir")
      result.triton_compile_cache_dir = value;
    else if (option == "--model-defaults-dir")
      result.model_defaults_dir = value;
    else if (option == "--artifacts")
      result.artifact_directory = value;
    else if (option == "--host")
      result.host = value;
    else if (option == "--port")
      result.port = parse_unsigned(value, option, 65535);
    else if (option == "--max-connections")
      result.maximum_connections = parse_unsigned(
          value, option, std::numeric_limits<std::uint32_t>::max());
    else if (option == "--base-gpu-id")
      result.base_gpu_id = parse_unsigned(value, option, std::numeric_limits<std::int8_t>::max());
    else if (option == "--tp-size" || option == "--tp" || option == "--tensor-parallel-size")
      result.tp_size = parse_unsigned(
          value, option, std::numeric_limits<std::uint32_t>::max());
    else if (option == "--ep-size" || option == "--ep" || option == "--expert-parallel-size")
      result.ep_size = parse_unsigned(
          value, option, std::numeric_limits<std::uint32_t>::max());
    else if (option == "--dp-size" || option == "--dp" || option == "--data-parallel-size")
      result.dp_size = parse_unsigned(
          value, option, std::numeric_limits<std::uint32_t>::max());
    else if (option == "--attn-dp-size" || option == "--attention-data-parallel-size")
      result.attn_dp_size = parse_unsigned(
          value, option, std::numeric_limits<std::uint32_t>::max());
    else if (option == "--load-balance-method")
      result.load_balance_method = parse_choice(value, option, {"auto", "round_robin",
          "follow_bootstrap_room", "total_requests", "total_tokens"});
    else if (option == "--pp-size" || option == "--pp" || option == "--pipeline-parallel-size")
      result.pp_size = parse_unsigned(
          value, option, std::numeric_limits<std::uint32_t>::max());
    else if (option == "--cp-size" || option == "--cp" || option == "--context-parallel-size")
      result.cp_size = parse_unsigned(
          value, option, std::numeric_limits<std::uint32_t>::max());
    else if (option == "--context-length") {
      result.context_length = parse_unsigned(
          value, option, std::numeric_limits<std::uint32_t>::max());
      result.context_length_explicit = true;
    }
    else if (option == "--max-total-tokens") {
      result.max_total_tokens = parse_unsigned(
          value, option, std::numeric_limits<std::uint32_t>::max());
      result.max_total_tokens_explicit = true;
    }
    else if (option == "--max-running-requests") {
      result.max_running_requests = parse_unsigned(
          value, option, std::numeric_limits<std::uint32_t>::max());
      result.max_running_requests_explicit = true;
    }
    else if (option == "--schedule-policy") {
      result.schedule_policy = value;
      if (value != "lpm" && value != "random" && value != "fcfs" &&
          value != "dfs-weight" && value != "lof" && value != "priority" &&
          value != "routing-key" && value != "hrrn")
        throw std::invalid_argument("unknown --schedule-policy: " + std::string(value));
    } else if (option == "--retraction-policy") {
      result.retraction_policy = value;
      if (value != "length" && value != "priority")
        throw std::invalid_argument("unknown --retraction-policy: " + std::string(value));
    } else if (option == "--prefill-max-requests") {
      result.prefill_max_requests = parse_signed(value, option);
      if (*result.prefill_max_requests <= 0)
        throw std::invalid_argument("--prefill-max-requests must be positive");
    } else if (option == "--num-continuous-decode-steps")
      result.num_continuous_decode_steps = parse_signed(value, option);
    else if (option == "--default-priority-value")
      result.default_priority_value = parse_signed(value, option);
    else if (option == "--max-queued-requests")
      result.max_queued_requests = parse_unsigned(
          value, option, std::numeric_limits<std::uint32_t>::max());
    else if (option == "--max-prefill-tokens")
      result.max_prefill_tokens = parse_unsigned(
          value, option, std::numeric_limits<std::uint32_t>::max());
    else if (option == "--chunked-prefill-size") {
      result.chunked_prefill_size = parse_signed(value, option);
      if (result.chunked_prefill_size < -1)
        throw std::invalid_argument(
            "--chunked-prefill-size must be -1 (disable), 0 (auto), or "
            "positive");
    } else if (option == "--prefill-decode-interval") {
      result.prefill_decode_interval = parse_signed(value, option);
      if (result.prefill_decode_interval < 0)
        throw std::invalid_argument("--prefill-decode-interval must be non-negative");
    } else if (option == "--prefill-delayer-max-delay-passes") {
      result.prefill_delayer_max_delay_passes = parse_signed(value, option);
      if (result.prefill_delayer_max_delay_passes <= 0)
        throw std::invalid_argument("--prefill-delayer-max-delay-passes must be positive");
    } else if (option == "--prefill-delayer-token-usage-low-watermark") {
      result.prefill_delayer_token_usage_low_watermark = parse_positive_double(value, option);
    } else if (option == "--prefill-delayer-queue-min-ratio") {
      result.prefill_delayer_queue_min_ratio = parse_positive_double(value, option);
    } else if (option == "--prefill-delayer-max-delay-ms") {
      result.prefill_delayer_max_delay_ms = parse_positive_double(value, option);
    } else if (option == "--prefill-delayer-max-wait-ms") {
      result.prefill_delayer_max_wait_ms = parse_positive_double(value, option);
    } else if (option == "--prefill-delayer-lone-wait-ms") {
      result.prefill_delayer_lone_wait_ms = parse_positive_double(value, option);
    } else if (option == "--schedule-conservativeness")
      result.schedule_conservativeness = parse_positive_double(value, option);
    else if (option == "--priority-scheduling-preemption-threshold")
      result.priority_scheduling_preemption_threshold =
          parse_signed(value, option);
    else if (option == "--mem-fraction-static")
      result.mem_fraction_static = parse_fraction(value, option);
    else if (option == "--swa-full-tokens-ratio")
      result.swa_full_tokens_ratio = parse_fraction(value, option);
    else if (option == "--cuda-graph-max-bs-decode" ||
             option == "--cuda-graph-max-bs-prefill") {
      auto& target = option == "--cuda-graph-max-bs-decode"
          ? result.cuda_graph_max_bs_decode : result.cuda_graph_max_bs_prefill;
      target = parse_unsigned(value, option,
          std::numeric_limits<std::uint32_t>::max());
      if (target == 0)
        throw std::invalid_argument(option + " must be positive");
    }
    else if (option == "--cuda-graph-backend-prefill") {
      // Only the breakable prefill backend is implemented, so `full` is
      // rejected instead of silently replaced.
      if (value == "full")
        throw std::invalid_argument("--cuda-graph-backend-prefill full is not implemented natively; "
                                    "use breakable or disabled");
      if (value != "breakable" && value != "disabled")
        throw std::invalid_argument("--cuda-graph-backend-prefill must be breakable or disabled");
      result.cuda_graph_backend_prefill = value;
      if (value == "disabled") result.disable_prefill_cuda_graph = true;
    }
    else if (option == "--cuda-graph-batch-sizes") {
      result.cuda_graph_batch_sizes = value;
    } else if (option == "--cache-policy") {
      if (value == "radix")
        result.disable_radix_cache = false;
      else if (value == "none")
        result.disable_radix_cache = true;
      else
        throw std::invalid_argument("--cache-policy must be radix or none");
    } else if (option == "--max-http-requests")
      result.maximum_http_requests = parse_unsigned(
          value, option, std::numeric_limits<std::uint32_t>::max());
    else if (option == "--max-batch-reqs-per-http-req")
      result.max_batch_reqs_per_http_req = parse_signed(value, option);
    else if (option == "--max-request-bytes")
      result.maximum_request_bytes = parse_unsigned(
          value, option, std::numeric_limits<std::uint32_t>::max());
    else if (option == "--api-key")
      result.api_key = value;
    else if (option == "--admin-api-key")
      result.admin_api_key = value;
    else if (option == "--cors-allow-origin")
      result.cors_allow_origin = value;
    else if (option == "--queue-timeout")
      result.request_waiting_timeout_seconds =
          parse_timeout_seconds(value, option);
    else if (option == "--request-timeout")
      result.request_running_timeout_seconds =
          parse_timeout_seconds(value, option);
    else if (option == "--stream-idle-timeout")
      result.stream_idle_timeout_seconds =
          parse_timeout_seconds(value, option);
    else if (option == "--watchdog-timeout")
      result.watchdog_timeout = parse_timeout_seconds(value, option);
    else if (option == "--speculative-algorithm") {
      std::string algorithm(value);
      std::transform(algorithm.begin(), algorithm.end(), algorithm.begin(),
          [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
      result.speculative_algorithm = algorithm == "NGRAM" || algorithm == "DFLASH"
          ? std::string(value)
          : parse_choice(value, option,
              {"none", "NONE", "NEXTN", "nextn", "EAGLE", "eagle", "DSPARK", "dspark"});
    }
    else if (option == "--speculative-ngram-min-bfs-breadth")
      result.speculative_ngram_min_bfs_breadth = parse_signed(value, option);
    else if (option == "--speculative-ngram-max-bfs-breadth")
      result.speculative_ngram_max_bfs_breadth = parse_signed(value, option);
    else if (option == "--speculative-ngram-match-type")
      result.speculative_ngram_match_type = parse_choice(value, option, {"BFS", "PROB"});
    else if (option == "--speculative-ngram-max-trie-depth")
      result.speculative_ngram_max_trie_depth = parse_signed(value, option);
    else if (option == "--speculative-ngram-capacity")
      result.speculative_ngram_capacity = parse_signed(value, option);
    else if (option == "--speculative-ngram-external-corpus-path")
      result.speculative_ngram_external_corpus_path = value;
    else if (option == "--speculative-ngram-external-sam-budget")
      result.speculative_ngram_external_sam_budget = parse_signed(value, option);
    else if (option == "--speculative-ngram-external-corpus-max-tokens")
      result.speculative_ngram_external_corpus_max_tokens = parse_signed(value, option);
    else if (option == "--speculative-draft-model-path" || option == "--speculative-draft-model")
      result.speculative_draft_model_path = value;
    else if (option == "--speculative-dflash-block-size")
      result.speculative_dflash_block_size = parse_signed(value, option);
    else if (option == "--speculative-draft-window-size")
      result.speculative_draft_window_size = parse_signed(value, option);
    else if (option == "--speculative-draft-sink-size")
      result.speculative_draft_sink_size = parse_signed(value, option);
    else if (option == "--speculative-draft-attention-backend")
      // Any backend name is accepted here; platform eligibility/fallback is
      // resolved by the speculative hook after loading the draft configuration.
      result.speculative_draft_attention_backend = value;
    else if (option == "--speculative-draft-kv-cache-dtype")
      result.speculative_draft_kv_cache_dtype = parse_choice(value, option,
          {"auto", "fp8_e5m2", "fp8_e4m3", "bf16", "bfloat16"});
    else if (option == "--speculative-adaptive-config")
      result.speculative_adaptive_config = value;
    else if (option == "--speculative-adaptive-policy")
      result.speculative_adaptive_policy = parse_choice(value, option, {"acceptance", "cost"});
    else if (option == "--speculative-moe-runner-backend") {
      if (value == "triton_kernel" || value == "triton_kernels")
        throw std::invalid_argument("the triton_kernels speculative MoE runner is not supported");
      result.speculative_moe_runner_backend = value;
    } else if (option == "--moe-a2a-backend" || option == "--speculative-moe-a2a-backend") {
      if (value == "flashinfer")
        throw std::invalid_argument(option + " flashinfer is now named flashinfer_nvlink_one_sided, which the native dispatcher does not implement");
      if (value != "none")
        throw std::invalid_argument(option + " " + std::string(value) + " has no native dispatcher (supported: none)");
    }
    else if (option == "--speculative-num-draft-tokens") {
      result.speculative_num_draft_tokens = parse_signed(value, option);
      speculative_numeric_args.emplace_back(option, result.speculative_num_draft_tokens);
    } else if (option == "--speculative-num-steps") {
      result.speculative_num_steps = parse_signed(value, option);
      speculative_numeric_args.emplace_back(option, result.speculative_num_steps);
    } else if (option == "--speculative-eagle-topk") {
      result.speculative_eagle_topk = parse_signed(value, option);
      speculative_numeric_args.emplace_back(option, result.speculative_eagle_topk);
    } else
      throw std::invalid_argument("unknown option: " + option);
  }
  auto algorithm = result.speculative_algorithm;
  std::transform(algorithm.begin(), algorithm.end(), algorithm.begin(),
      [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
  // Preserve the existing numeric range on all other algorithms. NGRAM's
  // integer fields are checked by the speculative hook and the corpus, in that
  // order.
  if (algorithm != "NGRAM") {
    for (const auto& [name, number] : speculative_numeric_args)
      if (number < 0 || number > std::numeric_limits<std::uint32_t>::max())
        throw std::invalid_argument(std::string(name) + " is out of range");
  }
  validate_grammar_backend(result.grammar_backend);
  if (!result.mm_attention_backend.empty() && result.mm_attention_backend != "auto" &&
      result.mm_attention_backend != "fa3" && result.mm_attention_backend != "fa4" &&
      result.mm_attention_backend != "triton_attn")
    throw std::invalid_argument("--mm-attention-backend " + result.mm_attention_backend +
                                " is not supported; native vision accepts auto (platform default), fa3, fa4 or triton_attn");
  for (auto** entry = environ; entry && *entry; ++entry) {
    const std::string_view variable(*entry);
    const auto name = variable.substr(0, variable.find('='));
    if (name.starts_with("SGLANG_INIT_NEW_TOKEN_RATIO") || name == "SGLANG_RETRACT_DECODE_STEPS")
      throw std::invalid_argument(std::string(name) + " is not supported by the native runtime; unset it");
  }
  if (result.model_path.empty() || result.artifact_directory.empty())
    throw std::invalid_argument("--model and --artifacts are required");
  if (result.port == 0 || result.tp_size == 0 || result.ep_size == 0 ||
      result.dp_size == 0 || result.pp_size == 0 || result.cp_size == 0 ||
      (result.context_length_explicit && result.context_length == 0) ||
      (result.max_running_requests_explicit && result.max_running_requests == 0))
    throw std::invalid_argument("port, parallel sizes and explicit capacities must be positive");
  if (result.maximum_request_bytes == 0)
    throw std::invalid_argument("--max-request-bytes must be positive");
  if (record_explicit && !seen.contains("--queue-timeout"))
    result.request_waiting_timeout_seconds =
        timeout_from_environment("SGLANG_REQ_WAITING_TIMEOUT");
  if (record_explicit && !seen.contains("--request-timeout"))
    result.request_running_timeout_seconds =
        timeout_from_environment("SGLANG_REQ_RUNNING_TIMEOUT");
  if (record_explicit && !seen.contains("--stream-idle-timeout"))
    result.stream_idle_timeout_seconds =
        timeout_from_environment("QVAC_GRID_STREAM_IDLE_TIMEOUT");
  if (!result.kernel_bundle.empty() && !result.kernel_bundle_record_dir.empty())
    throw std::invalid_argument("--kernel-bundle and --kernel-bundle-record-dir are mutually exclusive");
  in_addr parsed{};
  if (::inet_pton(AF_INET, result.host.c_str(), &parsed) != 1)
    throw std::invalid_argument("--host must be a valid IPv4 address");
  return result;
}

ServerArgs parse_server_args(int argc, char** argv) {
  return parse_server_args_into(argc, argv, ServerArgs{}, true);
}

void apply_server_arg_defaults(ServerArgs& args, const json::Value& values) {
  // Replay catalog values through the CLI parser. Its option handlers are
  // the single source of truth for names, types, ranges and enum choices.
  static const std::unordered_set<std::string> denied{
    "--help", "-h", "--model", "--model-path", "--artifacts", "--served-model-name",
    "--file-storage-path", "--host", "--port", "--api-key", "--admin-api-key", "--cors-allow-origin",
    "--base-gpu-id", "--tp-size", "--tp", "--tensor-parallel-size",
    "--ep-size", "--ep", "--expert-parallel-size", "--dp-size", "--dp", "--data-parallel-size",
    "--attn-dp-size", "--attention-data-parallel-size", "--enable-dp-attention",
    "--pp-size", "--pp", "--pipeline-parallel-size", "--cp-size", "--cp", "--context-parallel-size",
    "--disable-model-defaults", "--model-defaults-dir", "--trust-remote-code",
    "--speculative-draft-model-path", "--speculative-draft-model", "--speculative-adaptive-config", "--speculative-ngram-external-corpus-path", "--kernel-bundle", "--kernel-bundle-record-dir",
    "--kernel-bundle-install-root", "--triton-compile-python", "--triton-compile-sglang-source",
    "--triton-compile-cache-dir"};
  std::vector<std::string> tokens{"model-defaults"};
  const auto token = [](const json::Value& v) {
    if (v.is_null() || v.is_array() || v.is_boolean())
      throw std::invalid_argument("model default requires a CLI value");
    return v.is_string() ? v.string() : http_json::serialize_json(v);
  };
  std::unordered_set<std::string> fields;
  for (const auto& [key, value] : values.object()) {
    if (!fields.emplace(canonical_server_option(key)).second)
      throw std::invalid_argument("duplicate model default alias: " + key);
    if (!key.starts_with("--") || key.find_first_of("= \t\n") != std::string::npos || denied.contains(key))
      throw std::invalid_argument("forbidden model default flag: " + key);
    // Validate every entry, including explicit fields that will not apply.
    std::vector<std::string> words{"model-defaults", key};
    if (value.is_boolean()) {
      if (!value.boolean()) throw std::invalid_argument("CLI model default switch must be true: " + key);
    } else if (value.is_array()) {
      if (value.array().empty()) throw std::invalid_argument("empty model default list: " + key);
      for (const auto& item : value.array()) {
        auto word = token(item);
        if (word.starts_with("--")) throw std::invalid_argument("option in model default list: " + key);
        words.push_back(std::move(word));
      }
    } else words.push_back(token(value));
    std::vector<char*> check_argv;
    for (auto& word : words) check_argv.push_back(word.data());
    (void)parse_server_args_into(static_cast<int>(check_argv.size()), check_argv.data(), args, false);
    const auto canonical = canonical_server_option(key);
    if (std::find(args.explicit_server_options.begin(), args.explicit_server_options.end(), canonical) != args.explicit_server_options.end()) continue;
    tokens.insert(tokens.end(), words.begin() + 1, words.end());
  }
  std::vector<char*> argv;
  for (auto& token : tokens) argv.push_back(token.data());
  args = parse_server_args_into(static_cast<int>(argv.size()), argv.data(), args, false);
}

bool speculative_decoding_enabled(const ServerArgs& args) {
  std::string algorithm = args.speculative_algorithm;
  std::transform(algorithm.begin(), algorithm.end(), algorithm.begin(),
      [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
  return !algorithm.empty() && algorithm != "NONE";
}

bool speculative_dflash_family(const ServerArgs& args) {
  std::string algorithm = args.speculative_algorithm;
  std::transform(algorithm.begin(), algorithm.end(), algorithm.begin(),
      [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
  return algorithm == "DFLASH" || algorithm == "DSPARK";
}

void resolve_server_arg_names(ServerArgs& args) {
  // The current launcher has no disaggregation/DCP/unified-memory groups. Run
  // the HiCache ratio default first, even with HiCache disabled, then apply
  // active-path normalization once, before transporting values to the ranks.
  HiCacheResolutionContext hicache_context;
  if (speculative_decoding_enabled(args)) {
    auto algorithm = args.speculative_algorithm;
    std::transform(algorithm.begin(), algorithm.end(), algorithm.begin(),
        [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
    hicache_context.speculative_algorithm = algorithm == "NEXTN" ? "EAGLE" : algorithm;
  }
  handle_hicache_ratio_default(args, hicache_context);
  handle_hicache(args, hicache_context);
  // The decode graph runners pad to the next bucket and cannot replay only
  // exact explicit sizes, so that pairing is refused.
  if (args.disable_cuda_graph_padding && !args.cuda_graph_batch_sizes.empty())
    throw std::invalid_argument(
        "--disable-cuda-graph-padding with an explicit --cuda-graph-bs-decode "
        "list is not supported by the native decode graph runners");
  // memory_hook: an explicit list wins over max_bs, regardless of argv order.
  // An explicit max_bs is not capped by the device tier or running limit, so
  // it materializes here; the tier default resolves on the rank.
  if (args.cuda_graph_batch_sizes.empty() && args.cuda_graph_max_bs_decode > 0) {
    args.cuda_graph_batch_sizes = format_cuda_graph_batch_sizes(
        resolve_decode_cuda_graph_config({
            .max_bs = args.cuda_graph_max_bs_decode,
            .speculative = speculative_decoding_enabled(args),
            .disable_padding = args.disable_cuda_graph_padding}).bs);
  }
}

} // namespace qvac_grid
