#include "qvac_grid/entrypoints/server_args.h"
#include "qvac_grid/entrypoints/model_defaults.h"
#include "qvac_grid/constrained/grammar_backend_name.h"
#include "qvac_grid/model_loader/model_config.h"
#include "qvac_grid/layers/engram_config.h"
#include "qvac_grid/speculative/adaptive_spec_params.h"
#include "qvac_grid/entrypoints/dflash_server_args.h"
#include "qvac_grid/entrypoints/speculative_server_args.h"
#include <cstdlib>
#include <fstream>
#include "qvac_grid/speculative/ngram_config.h"
#include <iostream>
#include <iterator>
#include <limits>
#include <algorithm>
#include <cctype>

namespace qvac_grid {

void handle_linear_replayssm(ServerArgs& result, bool model_supports_spec) {
  const auto repr = [](const std::string& value) { return "'" + value + "'"; };
  const std::string decode = result.linear_attn_decode_backend.empty()
      ? result.linear_attn_backend : result.linear_attn_decode_backend;
  // A model-defaults catalog value enables the spec ring only on launches it
  // serves; elsewhere it is withdrawn. An explicit flag is never withdrawn;
  // the guards below reject it.
  const std::string spec_flag = "--enable-linear-replayssm-spec";
  if (result.enable_linear_replayssm_spec && result.applied_model_defaults.is_object() &&
      result.applied_model_defaults.object().contains(spec_flag)) {
    const auto draft_tokens = result.speculative_algorithm == "EAGLE"
        ? max_speculative_num_draft_tokens(result.speculative_adaptive,
              result.speculative_adaptive_config, result.speculative_num_draft_tokens)
        : result.speculative_num_draft_tokens;
    std::string reason;
    if (!model_supports_spec) reason = "the model has no native speculative ReplaySSM ring";
    else if (result.speculative_algorithm != "EAGLE" && result.speculative_algorithm != "DFLASH")
      reason = "speculative algorithm is not NEXTN/EAGLE or DFLASH";
    else if (result.speculative_eagle_topk > 1)
      reason = "EAGLE tree verify, --speculative-eagle-topk " +
               std::to_string(result.speculative_eagle_topk);
    else if (decode != "triton" && decode != "flashinfer")
      reason = "--linear-attn-decode-backend " + repr(decode);
    else if (result.enable_linear_replayssm) reason = "--enable-linear-replayssm";
    else if (draft_tokens > result.linear_replayssm_cache_len)
      reason = std::to_string(draft_tokens) + " draft tokens exceed --linear-replayssm-cache-len " +
               std::to_string(result.linear_replayssm_cache_len);
    if (!reason.empty()) {
      result.enable_linear_replayssm_spec = false;
      auto applied = result.applied_model_defaults.object();
      applied.erase(spec_flag);
      result.applied_model_defaults = json::Value(std::move(applied));
      std::clog << "model defaults: " << spec_flag << " not applied (" << reason << ")\n";
    }
  }
  // ReplaySSM buffered decode guards.
  if (result.enable_linear_replayssm) {
    if (decode != "triton" && decode != "helion")
      throw std::invalid_argument("--enable-linear-replayssm requires Triton, or Helion for "
          "KDA, as the linear-attn decode backend; got --linear-attn-decode-backend=" +
          repr(decode) + ".");
    const auto& strategy = result.mamba_radix_cache_strategy;
    if (!result.disable_radix_cache &&
        (strategy == "extra_buffer" || strategy == "extra_buffer_lazy"))
      throw std::invalid_argument("--enable-linear-replayssm requires --mamba-radix-cache-strategy "
          "no_buffer (the default); the extra_buffer ping-pong donation path is not yet "
          "supported (follow-up). Got --mamba-radix-cache-strategy=" + repr(strategy) + ".");
    if (result.linear_replayssm_cache_len < 1)
      throw std::invalid_argument("--linear-replayssm-cache-len must be >= 1, got " +
          std::to_string(result.linear_replayssm_cache_len) + ".");
  }
  // ReplaySSM spec-verify: linear-chain target verify via compact cached
  // replay (RFC #28511 Part B). The native server has no PD and runs the
  // static verify layout (SGLANG_RAGGED_VERIFY_MODE=static).
  if (result.enable_linear_replayssm_spec) {
    if (result.speculative_eagle_topk != 0 && result.speculative_eagle_topk != 1)
      throw std::invalid_argument("--enable-linear-replayssm-spec requires a linear draft chain "
          "(--speculative-eagle-topk in {None, 1}); the chunked verify kernel uses a "
          "strictly-lower causal mask and is invalid for EAGLE tree verify. Got "
          "--speculative-eagle-topk=" + std::to_string(result.speculative_eagle_topk) + ".");
    if (decode != "triton" && decode != "flashinfer")
      throw std::invalid_argument("--enable-linear-replayssm-spec requires the triton or "
          "flashinfer linear-attn decode backend, got --linear-attn-decode-backend=" +
          repr(decode) + ".");
    if (result.enable_linear_replayssm)
      throw std::invalid_argument("--enable-linear-replayssm-spec and --enable-linear-replayssm "
          "are mutually exclusive: they share the ring storage but drive it with incompatible "
          "cursor protocols (per-decode-forward vs per-verify-commit advance).");
    if (result.mamba_ssm_dtype.empty()) {
      std::cerr << "--enable-linear-replayssm-spec: setting --mamba-ssm-dtype float32 (cached "
                   "replay uses compensated checkpoint projection and materialization).\n";
      result.mamba_ssm_dtype = "float32";
    } else if (result.mamba_ssm_dtype != "float32") {
      std::cerr << "--enable-linear-replayssm-spec with --mamba-ssm-dtype="
                << result.mamba_ssm_dtype << ": the compact checkpoint is materialized after "
                   "each accepted verify window; validate long-sequence accuracy and throughput.\n";
    }
  }
  // Paths without an implementation are refused, never silently ignored.
  if (result.enable_linear_replayssm)
    throw std::invalid_argument("--enable-linear-replayssm (the buffered decode ring) has no "
                                "native implementation");
  if (result.enable_linear_replayssm_spec) {
    if (!model_supports_spec)
      throw std::invalid_argument("--enable-linear-replayssm-spec is not supported by this "
          "model's native runtime (its ModelAdapter declares no speculative ReplaySSM ring)");
    if (result.speculative_algorithm != "EAGLE" && result.speculative_algorithm != "DFLASH")
      throw std::invalid_argument("--enable-linear-replayssm-spec: the native ReplaySSM path "
          "serves NEXTN/EAGLE and DFLASH linear chains; got --speculative-algorithm " +
          (result.speculative_algorithm.empty() ? std::string("None")
                                                : result.speculative_algorithm));
  }
}

namespace {
// Unset is nullopt; true/1/yes/on and false/0/no/off parse.
std::optional<bool> env_bool(const char* name) {
  const char* raw = std::getenv(name);
  if (!raw) return std::nullopt;
  std::string value(raw);
  std::transform(value.begin(), value.end(), value.begin(),
      [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  if (value == "1" || value == "true" || value == "yes" || value == "on") return true;
  if (value == "0" || value == "false" || value == "no" || value == "off") return false;
  throw std::invalid_argument(std::string(name) + " must be a boolean, got '" + raw + "'");
}

// The common speculative-decoding checks and the DFlash checks on the CUDA
// platform. The native server is CUDA-only, without PD. The DFlash
// attention-DP checks run after handle_data_parallelism
// (handle_dflash_data_parallelism), on the resolved DP layout.
void resolve_dflash_launch(ServerArgs& result) {
  const auto warning = [](const std::string& message) { std::cerr << message << '\n'; };
  SpeculativeValidationContext common;
  common.device = "cuda";
  common.warning = warning;
  // The generic speculative-decoding checks run before the DFlash checks.
  common.dp_spec_prefill_coordination =
      env_bool("SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION").value_or(false);
  validate_speculative_server_args(result, common);
  DFlashResolutionContext c;
  c.device = "cuda";
  c.platform_name = "CudaPlatform";
  // attention_backends_of(resolved_view(server_args)): the prefill backend.
  if (!result.prefill_attention_backend.empty()) c.target_prefill_backend = result.prefill_attention_backend;
  else if (!result.attention_backend.empty()) c.target_prefill_backend = result.attention_backend;
  c.fallback_backend = "flashinfer";
  c.load_draft_config = [path = result.speculative_draft_model_path / "config.json"] {
    std::ifstream file(path);
    if (!file) throw std::invalid_argument("cannot open DFLASH draft configuration: " + path.string());
    return json::parse(std::string(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()));
  };
  c.draft_kv_ring_switch = env_bool("SGLANG_ENABLE_DFLASH_DRAFT_KV_RING");
  c.dp_spec_prefill_coordination = common.dp_spec_prefill_coordination;
  c.warning = warning;
  resolve_dflash_server_args(result, c);
  if (result.speculative_dflash_draft_kv_ring)
    throw std::invalid_argument("DFLASH draft KV ring storage is not implemented natively; "
        "set SGLANG_ENABLE_DFLASH_DRAFT_KV_RING=0");
  if (result.speculative_draft_window_size)
    throw std::invalid_argument("--speculative-draft-window-size (DFLASH compact draft cache) "
        "has no native serving attachment yet");
  resolve_dflash_draft_kv_cache_dtype(result, c.load_draft_config());
}

// Alias resolution of --speculative-algorithm.
std::string canonical_speculative_algorithm(const std::string& requested) {
  if (requested.empty()) return requested;
  auto algorithm = requested;
  std::transform(algorithm.begin(), algorithm.end(), algorithm.begin(),
      [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
  if (algorithm == "NEXTN" || algorithm == "EAGLE") return "EAGLE";
  if (algorithm == "NGRAM" || algorithm == "DFLASH") return algorithm;
  if (algorithm == "DSPARK") return "dspark";
  if (algorithm == "NONE") return "none";
  throw std::invalid_argument("unsupported --speculative-algorithm: " + requested);
}

// The launch's speculative algorithm combined with flags the model's native
// classes do not serve together, or nullopt. Explicit algorithms reject
// (handle_data_parallelism); catalog algorithms are withdrawn.
std::optional<std::string> unsupported_speculation(const ServerArgs& args,
                                                   const ModelAdapter* adapter) {
  // Serves the combinations with DP attention that a model's classes wire;
  // others reject. Each algorithm's handler keeps its own rejections (e.g.
  // NGRAM's).
  if (args.speculative_algorithm.empty() || args.speculative_algorithm == "none" ||
      args.attn_dp_size <= 1 || !adapter || !adapter->supports_attention_data_parallel() ||
      adapter->supports_attention_data_parallel_speculation(args))
    return std::nullopt;
  return "no native attention data parallel implementation of --speculative-algorithm " +
      args.speculative_algorithm +
      (args.enable_hierarchical_cache ? " with --enable-hierarchical-cache" : "") +
      " (--attn-dp-size " + std::to_string(args.attn_dp_size) + ")";
}

// Deprecated DP attention flags: `--dp-size N --enable-dp-attention` becomes
// `--attn-dp-size N`, before any handler reads the DP layout.
void handle_deprecated_dp_attention(ServerArgs& result) {
  if (!result.enable_dp_attention) return;
  if (result.attn_dp_size == 1) {
    result.attn_dp_size = result.dp_size;
    result.dp_size = 1;
  }
  result.enable_dp_attention = false;
}

// Data-parallel defaults, DP LM-head validation and the load-balance method
// (non-PD). Tier-derived chunk sizes split on the rank
// (resolve_rank_scheduler_args), which owns the GPU-memory tier.
void handle_data_parallelism(ServerArgs& result, const ModelAdapter* adapter,
                             const std::vector<std::string>& architectures) {
  if (result.attn_dp_size < 1)
    throw std::invalid_argument("--attn-dp-size must be positive (got " +
                                std::to_string(result.attn_dp_size) + ").");
  if (result.attn_dp_size > 1 && result.dp_size > 1)
    throw std::invalid_argument("--dp-size " + std::to_string(result.dp_size) +
        " with --attn-dp-size " + std::to_string(result.attn_dp_size) +
        ": data-parallel replicas combined with attention data parallelism are not supported.");
  if (result.dp_size * result.attn_dp_size == 1) result.enable_dp_lm_head = false;
  if (result.attn_dp_size > 1) {
    if (!adapter || !adapter->supports_attention_data_parallel())
      throw std::invalid_argument((architectures.empty() ? std::string("this model")
          : architectures.front()) + " has no native attention data parallel "
          "implementation (--attn-dp-size " + std::to_string(result.attn_dp_size) + ")");
    if (const auto reason = unsupported_speculation(result, adapter))
      throw std::invalid_argument((architectures.empty() ? std::string("this model")
          : architectures.front()) + " has " + *reason);
    if (result.enable_hierarchical_cache && !adapter->supports_attention_data_parallel_hicache())
      throw std::invalid_argument((architectures.empty() ? std::string("this model")
          : architectures.front()) + " has no native attention data parallel HiCache "
          "implementation (--attn-dp-size " + std::to_string(result.attn_dp_size) +
          " with --enable-hierarchical-cache)");
    if (result.tp_size % result.attn_dp_size != 0)
      throw std::invalid_argument("tp_size must be divisible by attn_dp_size * attn_cp_size");
    // The decision needs a DP-synchronized is_extend_in_batch; the DP scheduler
    // has no such early-result vote.
    if (result.disable_overlap_after_prefill)
      throw std::invalid_argument("--disable-overlap-after-prefill is not implemented with "
          "attention data parallelism (--attn-dp-size " + std::to_string(result.attn_dp_size) + ")");
    result.schedule_conservativeness *= 0.3;
    if (result.chunked_prefill_size != 0)
      split_chunked_prefill_size(result);
  }
  if (result.enable_dp_lm_head && result.attn_dp_size <= 1)
    throw std::invalid_argument("--enable-dp-lm-head requires attention DP (--attn-dp-size).");
  if (result.load_balance_method == "auto") result.load_balance_method = "round_robin";
}

// The SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION check, for every launch,
// before the algorithm handlers.
bool handle_dp_spec_prefill_coordination(const ServerArgs& args) {
  if (!env_bool("SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION").value_or(false)) return false;
  const auto& algorithm = args.speculative_algorithm;
  if (algorithm != "EAGLE" && algorithm != "EAGLE3" && algorithm != "dspark")
    throw std::invalid_argument("DP spec/prefill coordination requires single-layer EAGLE, EAGLE3 or DSPARK");
  return true;
}

// The launch-layout half of the DSpark attention-DP checks below: the
// --enable-dp-lm-head requirement and the model's draft-layout check. A
// catalog DSpark yields to explicit DP flags these rule out.
std::optional<std::string> dspark_data_parallel_layout_rejection(const ServerArgs& args,
                                                                 const ModelAdapter* adapter) {
  if (args.speculative_algorithm != "dspark" || args.attn_dp_size <= 1) return std::nullopt;
  if (!args.enable_dp_lm_head) return "DSpark with dp attention requires --enable-dp-lm-head.";
  return adapter ? adapter->attention_data_parallel_draft_rejection(args) : std::nullopt;
}

// The launch-layout half of the DFLASH attention-DP checks: a catalog DFLASH
// yields to explicit DP flags without the DP LM head it requires.
std::optional<std::string> dflash_data_parallel_layout_rejection(const ServerArgs& args) {
  if (args.speculative_algorithm != "DFLASH" || args.attn_dp_size <= 1 || args.enable_dp_lm_head)
    return std::nullopt;
  return "DFLASH with dp attention requires --enable-dp-lm-head.";
}

// The DFLASH attention-DP checks on CUDA, after handle_data_parallelism. There
// is no attention context parallelism (attn_cp_size 1). With
// SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION set, resolve_dflash_launch has
// already raised the generic message first.
void handle_dflash_data_parallelism(const ServerArgs& result) {
  if (result.speculative_algorithm != "DFLASH" || result.attn_dp_size <= 1) return;
  DFlashResolutionContext c;
  c.device = "cuda";
  c.platform_name = "CudaPlatform";
  c.attn_dp_enabled = true;
  c.enable_dp_lm_head = result.enable_dp_lm_head;
  c.attn_cp_size = 1;
  c.dp_spec_prefill_coordination =
      env_bool("SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION").value_or(false);
  validate_dflash_attention_data_parallel(c);
}

// The DSpark attention-DP checks on CUDA (after handle_data_parallelism), then
// the model's draft-layout check. There is no --moe-a2a-backend (always
// "none", which every architecture lists) and no attention CP, so no a2a or CP
// checks apply.
void handle_dspark_data_parallelism(const ServerArgs& result, const ModelAdapter* adapter) {
  if (result.speculative_algorithm != "dspark" || result.attn_dp_size <= 1) return;
  if (!result.enable_dp_lm_head)
    throw std::invalid_argument(*dspark_data_parallel_layout_rejection(result, adapter));
  // speculative/ragged_verify.read_ragged_verify_mode.
  const char* raw_mode = std::getenv("SGLANG_RAGGED_VERIFY_MODE");
  const std::string mode = raw_mode ? raw_mode : "static";
  if (mode != "static" && mode != "cap-accept" && mode != "compact")
    throw std::invalid_argument("invalid SGLANG_RAGGED_VERIFY_MODE='" + mode +
        "'; expected one of 'static', 'cap-accept', 'compact'");
  if (env_bool("SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION").value_or(false) && mode != "static")
    throw std::invalid_argument(
        "DSpark DP MoE or prefill coordination requires SGLANG_RAGGED_VERIFY_MODE=static.");
  // Native DSpark verifies the static layout only.
  if (mode != "static")
    throw std::invalid_argument("DSpark with dp attention: SGLANG_RAGGED_VERIFY_MODE=" + mode +
        " has no native implementation (static only)");
  if (const auto rejection = dspark_data_parallel_layout_rejection(result, adapter))
    throw std::invalid_argument(*rejection);
}
}  // namespace

void split_chunked_prefill_size(ServerArgs& args) {
  if (args.attn_dp_size <= 1 || args.chunked_prefill_size == 0 ||
      args.original_chunked_prefill_size != 0)
    return;
  const auto dp = static_cast<std::int64_t>(args.attn_dp_size);
  const auto original = args.chunked_prefill_size;
  // Python floor division: -1 (chunking off) stays -1.
  auto split = original / dp;
  if (original % dp != 0 && original < 0) --split;
  args.original_chunked_prefill_size = original;
  // A non-positive size means chunking off, but 0 here means "auto", so the
  // off state is spelled -1.
  args.chunked_prefill_size = split > 0 ? split : -1;
  std::cerr << "DP attention is enabled. chunked prefill size is adjusted from "
            << original << " to " << args.chunked_prefill_size << ".\n";
}

void resolve_server_args(ServerArgs& result) {
  handle_deprecated_dp_attention(result);
  const auto config = ModelConfig::from_model_directory(result.model_path);
  const auto adapter = find_model_adapter(config.architectures);
  // Catalog launch-layout defaults stand in for omitted layout flags, so the
  // adapter overrides and catalog matching below see them as if passed.
  resolve_launch_layout_defaults(result, config);
  // Model adapter defaults are the lower layer. The catalog can replace them;
  // it never replaces an explicit user value.
  const auto model_requests = adapter ? adapter->default_max_running_requests() : std::nullopt;
  if (!result.max_running_requests_explicit && model_requests)
    result.max_running_requests = *model_requests;
  if (adapter && adapter->supports_decoder_swa_bounded_replay())
    adapter->apply_server_arg_overrides(result);
  else {
    // Decoder SWA bounded replay exists only in the models that resolve it.
    if (result.enable_decoder_swa_bounded_replay.value_or(false))
      throw std::invalid_argument("--enable-decoder-swa-bounded-replay: this model has no "
                                  "decoder SWA bounded replay");
    result.enable_decoder_swa_bounded_replay = false;
    if (adapter) adapter->apply_server_arg_overrides(result);
  }
  resolve_model_defaults(result, config, [&](ServerArgs candidate) {
    candidate.speculative_algorithm = canonical_speculative_algorithm(candidate.speculative_algorithm);
    if (auto reason = unsupported_speculation(candidate, adapter.get())) return reason;
    if (auto reason = dflash_data_parallel_layout_rejection(candidate)) return reason;
    return dspark_data_parallel_layout_rejection(candidate, adapter.get());
  }, [&](const ServerArgs& candidate) {
    // Catalog values the launch rules out: a breakable prefill backend the
    // model cannot run under attention DP, the early prefill result
    // (handle_data_parallelism rejects it with DP), the prefill delayer
    // outside speculative attention DP, and split-K QSA decode under
    // deterministic inference.
    std::vector<std::string> unsupported;
    // The prefill delayer negotiates on the speculative prefill gate.
    if (candidate.enable_prefill_delayer &&
        (candidate.attn_dp_size <= 1 || !speculative_decoding_enabled(candidate)))
      unsupported.push_back("--enable-prefill-delayer");
    // Split-K QSA decode is not batch invariant (rejected below when explicit).
    if (candidate.enable_split_k_qsa_decode && candidate.enable_deterministic_inference)
      unsupported.push_back("--enable-split-k-qsa-decode");
    if (candidate.attn_dp_size <= 1) return unsupported;
    if (candidate.cuda_graph_backend_prefill == "breakable" && adapter &&
        !adapter->supports_attention_data_parallel_prefill_cuda_graph())
      unsupported.push_back("--cuda-graph-backend-prefill");
    if (candidate.disable_overlap_after_prefill)
      unsupported.push_back("--disable-overlap-after-prefill");
    return unsupported;
  });
  // Prefill CUDA-graph compatibility: an unlocked prefill backend is turned off
  // for these models; a user or model-default backend choice is kept.
  if (adapter && adapter->prefill_cuda_graph_off_by_default() &&
      result.cuda_graph_backend_prefill.empty() && !result.disable_prefill_cuda_graph &&
      !result.disable_cuda_graph) {
    std::cerr << "Disabling breakable prefill CUDA graph by default for compressed-KV attention. "
                 "Set --cuda-graph-backend-prefill=breakable to opt in.\n";
    result.disable_prefill_cuda_graph = true;
  }
  resolve_server_arg_names(result);
  if(result.mm_feature_transport!="" && result.mm_feature_transport!="cpu")
    throw std::invalid_argument("native multimodal feature transport supports cpu only");
  if(result.disable_fast_image_processor || result.image_processor_backend=="pil")
    throw std::invalid_argument("native PIL image processor backend is not available");
  validate_grammar_backend(result.grammar_backend);
  if (result.grammar_backend.empty()) result.grammar_backend = "xgrammar";
  // Aliases resolve after CLI parsing, before speculative defaults.
  result.speculative_algorithm = canonical_speculative_algorithm(result.speculative_algorithm);
  if (result.enable_prefill_delayer &&
      (result.attn_dp_size <= 1 || !speculative_decoding_enabled(result)))
    throw std::invalid_argument("--enable-prefill-delayer is implemented for speculative "
        "decoding with attention data parallelism (--attn-dp-size above 1)");
  // DFLASH consumes these through its launch hook. Other algorithms keep
  // the previous rejection; accepting them would silently ignore the policy.
  const bool dflash = result.speculative_algorithm == "DFLASH";
  for (const auto& [option, supplied] : {
      std::pair{"--speculative-dflash-block-size", result.speculative_dflash_block_size.has_value()},
      std::pair{"--speculative-draft-window-size", result.speculative_draft_window_size.has_value()},
      std::pair{"--speculative-draft-sink-size", result.speculative_draft_sink_size.has_value()},
      std::pair{"--speculative-use-block-verification", result.speculative_use_block_verification},
      std::pair{"--speculative-use-rejection-sampling", result.speculative_use_rejection_sampling},
      std::pair{"--speculative-draft-attention-backend", !result.speculative_draft_attention_backend.empty()},
      std::pair{"--speculative-draft-kv-cache-dtype", result.speculative_draft_kv_cache_dtype.has_value()}}) {
    if (!dflash && (supplied || std::find(result.explicit_server_options.begin(),
        result.explicit_server_options.end(), option) != result.explicit_server_options.end()))
      throw std::invalid_argument(std::string(option) + " has no native serving attachment yet");
  }
  if(!result.speculative_draft_model_path.empty()) {
    if(result.speculative_algorithm.empty() || result.speculative_algorithm=="none")
      throw std::invalid_argument("--speculative-draft-model-path requires speculative decoding");
    if(!dflash && result.speculative_algorithm != "NGRAM" && std::filesystem::weakly_canonical(result.speculative_draft_model_path)!=std::filesystem::weakly_canonical(result.model_path))
      throw std::invalid_argument("native draft loading supports the original checkpoint's model-owned draft only; a distinct --speculative-draft-model-path is unsupported");
  }
  if (adapter && adapter->supports_engram())
    result.engram_config = EngramConfig::from_json(result.engram_config).to_json();
  else if (!result.engram_config.is_null())
    throw std::invalid_argument("--engram-config requires a model with Engram support");
  // Model defaults are applied before the speculative ones, so a model's
  // request limit (DeepSeek V4: 256) wins over EAGLE's 48.
  // Without either the limit stays unresolved; 256 is then only a pre-sizing
  // placeholder, which the pools cap.
  result.max_running_requests_unresolved = !result.max_running_requests_explicit && !model_requests;
  if (!result.max_running_requests_explicit && !model_requests)
    result.max_running_requests = 256;
  // Adaptive speculation is disabled or initialized before the algorithm
  // handlers. Cost-driven widths need batch-invariant target arithmetic: the
  // non-deterministic path changes greedy tokens when verify widths change.
  if (result.speculative_adaptive && result.speculative_adaptive_policy == "cost" &&
      result.speculative_algorithm != "dspark" && result.speculative_algorithm != "NGRAM" &&
      !result.enable_deterministic_inference)
    throw std::invalid_argument(
        "--speculative-adaptive-policy cost requires --enable-deterministic-inference "
        "to preserve greedy tokens across verify widths");
  bool dspark_cost = result.speculative_adaptive &&
      result.speculative_algorithm == "dspark" && result.speculative_adaptive_policy == "cost";
  if (dspark_cost && result.attn_dp_size > 1) {
    // Adaptive speculation is disabled under DP: tier decisions are per rank.
    std::cerr << "speculative_adaptive disabled: attention DP is not supported (adaptive tier "
                 "decisions are not synchronized across DP ranks). Falling back to static "
                 "speculative params.\n";
    result.speculative_adaptive = false;
    dspark_cost = false;
  }
  if (dspark_cost) {
    // DSpark's verifier requires an anchor and at least one draft. Do not
    // silently rewrite zero-step candidate slots.
    const auto candidates = resolve_candidate_steps_from_config(result.speculative_adaptive_config);
    if (candidates.front() == 0)
      throw std::invalid_argument("DSpark cost policy requires positive candidate_steps in "
          "--speculative-adaptive-config; zero-draft DSpark verification is unsupported");
    if (result.disable_cuda_graph || result.disable_decode_cuda_graph)
      throw std::invalid_argument("DSpark cost policy requires decode CUDA graphs");
  }
  if (result.speculative_adaptive && !dspark_cost) {
    const std::string shown = result.speculative_algorithm.empty() ? "None"
        : result.speculative_algorithm == "dspark" ? "DSPARK" : result.speculative_algorithm;
    if (const auto reason = adaptive_unsupported_reason(shown, result.speculative_eagle_topk,
                                                        result.attn_dp_size > 1)) {
      std::cerr << "speculative_adaptive disabled: " << *reason
                << ". Falling back to static speculative params.\n";
      result.speculative_adaptive = false;
    } else {
      const auto candidates = resolve_candidate_steps_from_config(result.speculative_adaptive_config);
      if (result.speculative_eagle_topk == 0) result.speculative_eagle_topk = 1;
      const bool explicit_steps = std::find(result.explicit_server_options.begin(),
          result.explicit_server_options.end(), "--speculative-num-steps") !=
          result.explicit_server_options.end() || result.speculative_num_steps != 0;
      if (!explicit_steps)
        result.speculative_num_steps = static_cast<std::uint32_t>(candidates[candidates.size() / 2]);
      if (std::find(candidates.begin(), candidates.end(), result.speculative_num_steps) == candidates.end()) {
        std::string listed;
        for (const auto step : candidates) listed += (listed.empty() ? "" : ", ") + std::to_string(step);
        throw std::invalid_argument("--speculative-num-steps=" + std::to_string(result.speculative_num_steps) +
            " is not in the adaptive config candidate_steps [" + listed + "]. Pass one of those values.");
      }
      // Native runtimes treat zero steps as no speculation at startup; the
      // zero-step state is reached at run time only.
      if (result.speculative_num_steps == 0)
        throw std::invalid_argument("native --speculative-adaptive needs a positive initial --speculative-num-steps");
      result.speculative_num_draft_tokens = result.speculative_num_steps + 1;
    }
  }
  if (dflash) resolve_dflash_launch(result);
  if (result.speculative_algorithm == "dspark") {
    if(result.speculative_num_draft_tokens==0) {
      const auto draft=ModelConfig::from_model_directory(result.speculative_draft_model_path.empty() ? result.model_path : result.speculative_draft_model_path);
      if(draft.dspark_block_size<=0 || draft.dspark_block_size>=std::numeric_limits<std::uint32_t>::max())
        throw std::invalid_argument("DSpark draft checkpoint lacks a valid dspark_block_size; pass --speculative-num-draft-tokens");
      result.speculative_num_draft_tokens=static_cast<std::uint32_t>(draft.dspark_block_size+1);
    }
    if(result.speculative_num_draft_tokens<=1)
      throw std::invalid_argument("DSpark --speculative-num-draft-tokens must include at least one draft token and the anchor");
    if (dspark_cost) {
      const auto candidates = resolve_candidate_steps_from_config(result.speculative_adaptive_config);
      if (std::find(candidates.begin(), candidates.end(), result.speculative_num_draft_tokens - 1) == candidates.end())
        throw std::invalid_argument("DSpark initial draft width is outside the adaptive candidate_steps");
    }
    result.speculative_num_steps=1;result.speculative_eagle_topk=1;
  }
  if (result.speculative_algorithm == "EAGLE") {
    if (result.max_running_requests_unresolved) {
      result.max_running_requests = 48;
      result.max_running_requests_unresolved = false;
    }
    // Mixed steps degrade running requests to a plain one-token decode.
    result.enable_mixed_chunk = false;
    if (result.speculative_num_steps == 0) {
      if (result.speculative_eagle_topk != 0 || result.speculative_num_draft_tokens != 0)
        throw std::invalid_argument(
            "--speculative-eagle-topk and --speculative-num-draft-tokens require "
            "--speculative-num-steps");
      // Default steps, top-k and draft tokens: (3, 1, 4) for every
      // architecture this server serves with an EAGLE draft.
      result.speculative_num_steps = 3;
      result.speculative_eagle_topk = 1;
      result.speculative_num_draft_tokens = 4;
    }
    if (result.speculative_eagle_topk == 0)
      throw std::invalid_argument("--speculative-eagle-topk must be positive");
    if (result.speculative_eagle_topk == 1 &&
        result.speculative_num_draft_tokens != result.speculative_num_steps + 1)
      result.speculative_num_draft_tokens = result.speculative_num_steps + 1;
  }
  if (result.speculative_algorithm == "NGRAM")
    resolve_ngram_server_args(result, "cuda", result.attn_dp_size > 1);
  result.requested_max_running_requests = result.max_running_requests_explicit
      ? std::optional<std::size_t>(result.max_running_requests) : std::nullopt;
  // Resolve checkpoint-dependent defaults before launching any rank.
  if (result.enable_fused_indexer_prefill && (!adapter || !adapter->supports_fused_indexer_prefill()))
    throw std::invalid_argument("--enable-fused-indexer-prefill requires a model with a fused prefill scorer");
  if (result.enable_fused_hc_up_mix && (!adapter || !adapter->supports_fused_hc_kernels()))
    throw std::invalid_argument("--enable-fused-hc-up-mix requires a model with a hyperconnection mix");
  if (result.enable_fused_hc_combine_gate && (!adapter || !adapter->supports_fused_hc_kernels()))
    throw std::invalid_argument("--enable-fused-hc-combine-gate requires a model with a hyperconnection mix");
  if (result.enable_split_k_qsa_decode && (!adapter || !adapter->supports_split_k_qsa_decode()))
    throw std::invalid_argument("--enable-split-k-qsa-decode requires a model with QSA sparse attention");
  // The split count follows the batch size, so a row's result depends on
  // the batch it runs in.
  if (result.enable_deterministic_inference && result.enable_split_k_qsa_decode)
    throw std::invalid_argument(
        "--enable-split-k-qsa-decode is not batch invariant and cannot be combined with "
        "--enable-deterministic-inference");
  if (result.enable_two_batch_overlap &&
      (!adapter || !adapter->supports_two_batch_overlap() || result.tp_size <= 1 ||
       result.attn_dp_size != result.tp_size || result.ep_size != result.tp_size))
    throw std::invalid_argument("--enable-two-batch-overlap requires a supported model and attention DP = EP = TP > 1");
  if (result.enable_tbo_fused_moe_finalize &&
      (!result.enable_two_batch_overlap || result.moe_runner_backend != "humming_adaptive"))
    throw std::invalid_argument("--enable-tbo-fused-moe-finalize requires two-batch overlap and humming_adaptive experts");
  bool sizes_kv_from_memory = false;
  if (result.swa_full_tokens_ratio && (!adapter || !adapter->supports_swa_full_tokens_ratio()))
    throw std::invalid_argument("--swa-full-tokens-ratio is unsupported by this model's pools");
  if (adapter) sizes_kv_from_memory = adapter->sizes_kv_cache_from_memory();
  // --language-model-only never builds the encoder.
  if (result.language_model_only && result.enable_multimodal.value_or(false))
    throw std::invalid_argument("--language-model-only cannot be combined with --enable-multimodal");
  if (result.language_model_only && adapter && !adapter->supports_language_model_only() &&
      ModelConfig::from_model_directory(result.model_path).has_image_tokens)
    throw std::invalid_argument("--language-model-only is unsupported by this model's multimodal adapter");
  // The mamba radix-cache strategy.
  if (const auto mamba = adapter ? adapter->mamba_radix_cache_model(result.model_path, result)
                                 : std::nullopt) {
    const auto strategy = requested_mamba_radix_cache_strategy(
        result.mamba_radix_cache_strategy, result.mamba_scheduler_strategy);
    const auto resolved = resolve_mamba_radix_cache({.strategy = strategy,
        .disable_radix_cache = result.disable_radix_cache,
        .disable_overlap_schedule = result.disable_overlap_schedule,
        .linear_attn_backend = result.linear_attn_backend,
        .model = *mamba});
    result.mamba_radix_cache_strategy =
        resolved.uses_mamba_radix_cache ? std::string(resolved.strategy_name()) : strategy;
    result.mamba_scheduler_strategy.clear();
    result.disable_overlap_schedule = resolved.disable_overlap_schedule;
  }
  handle_linear_replayssm(result, adapter && adapter->supports_linear_replayssm_spec());
  handle_data_parallelism(result, adapter.get(), config.architectures);
  const bool dp_spec_prefill_coordination = handle_dp_spec_prefill_coordination(result);
  handle_dflash_data_parallelism(result);
  handle_dspark_data_parallelism(result, adapter.get());
  // Coordinated DP spec/prefill scheduling acts only under attention DP; it is
  // not implemented, so a DP launch rejects it instead of ignoring it.
  if (dp_spec_prefill_coordination && result.attn_dp_size > 1)
    throw std::invalid_argument("SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION=1 (DP spec/prefill "
        "coordination) has no native implementation with attention DP");
  if (!result.context_length_explicit) {
    if (config.derived_context_length <= 0 ||
        config.derived_context_length > std::numeric_limits<std::uint32_t>::max())
      throw std::invalid_argument("checkpoint has no supported context length; pass --context-length");
    result.context_length = static_cast<std::uint32_t>(config.derived_context_length);
  }
  if (result.port == 0 || result.tp_size == 0 ||
      result.ep_size == 0 || result.dp_size == 0 ||
      result.pp_size == 0 || result.cp_size == 0 ||
      result.context_length == 0 || result.max_running_requests == 0)
    throw std::invalid_argument(
        "--port, --tp-size, and --context-length must be positive");
  if (result.max_total_tokens == 0 && !sizes_kv_from_memory) {
    // --max-total-tokens must exceed --context-length; a family that takes
    // its KV budget from the flags gets a fixed 64-token headroom.
    constexpr std::uint32_t kDefaultKvHeadroomTokens = 64;
    if (result.context_length >
        std::numeric_limits<std::uint32_t>::max() - kDefaultKvHeadroomTokens)
      throw std::invalid_argument("--context-length is too large");
    result.max_total_tokens = result.context_length + kDefaultKvHeadroomTokens;
  }
  // Memory-sized workers cap each request by both context and KV capacity. An
  // explicit pool limit need not hold a full checkpoint-context request.
  if (!sizes_kv_from_memory && result.max_total_tokens != 0 &&
      result.max_total_tokens <= result.context_length)
    throw std::invalid_argument(
        "--max-total-tokens must exceed --context-length");
  if (result.mem_fraction_static != 0.0 &&
      !result.max_total_tokens_explicit && !sizes_kv_from_memory)
    throw std::invalid_argument(
        "--mem-fraction-static currently requires an explicit "
        "--max-total-tokens so the native AOT runtime has a deterministic "
        "KV allocation before CUDA initialization");
}

// The runtime context of the parsed flags: local tensor-parallel ranks on
// devices 0..N-1, and the flags as the model adapters see them.
qvac_grid::ModelRuntimeContext make_runtime_context(const ServerArgs &options) {
  if (options.base_gpu_id<0 || options.base_gpu_id+options.tp_size>128)
    throw std::invalid_argument("--base-gpu-id and --tp-size exceed the supported CUDA device index range");
  std::vector<int> devices(options.tp_size);
  for (std::size_t rank = 0; rank < devices.size(); ++rank)
    devices[rank] = static_cast<int>(options.base_gpu_id+rank);
  qvac_grid::ParallelConfig parallel =
      qvac_grid::ParallelConfig::local_tensor_parallel(std::move(devices));
  parallel.ep_size = static_cast<std::int64_t>(options.ep_size);
  parallel.dp_size = static_cast<std::int64_t>(options.dp_size);
  parallel.attn_dp_size = static_cast<std::int64_t>(options.attn_dp_size);
  parallel.pp_size =
      static_cast<std::int64_t>(options.pp_size);
  parallel.cp_size = static_cast<std::int64_t>(options.cp_size);
  parallel.validate_coordinator();
  return qvac_grid::ModelRuntimeContext{
      .server_args = std::make_shared<ServerArgs>(options),
      .model_directory = options.model_path,
      .artifact_directory = options.artifact_directory,
      .parallel = std::move(parallel),
      .max_sequence_length = options.context_length,
      .max_total_tokens = options.max_total_tokens,
      .max_running_requests = options.max_running_requests,
      .requested_max_running_requests =
          options.max_running_requests_explicit
              ? std::optional<std::size_t>(options.max_running_requests)
              : std::nullopt,
      .max_prefill_tokens = options.max_prefill_tokens,
      .chunked_prefill_size = options.chunked_prefill_size,
      .disable_cuda_graph = options.disable_cuda_graph,
      .disable_decode_cuda_graph = options.disable_decode_cuda_graph,
      .disable_prefill_cuda_graph = options.disable_prefill_cuda_graph,
      .disable_custom_all_reduce = options.disable_custom_all_reduce,
      // Deterministic inference turns the symmetric-memory all-reduce off at
      // TP > 1 (its byte threshold would make the reduce follow the token
      // count).
      .enable_torch_symm_mem =
          options.enable_torch_symm_mem &&
          !(options.enable_deterministic_inference &&
            options.tp_size > 1),
      .cuda_graph_batch_sizes = options.cuda_graph_batch_sizes,
      .enable_radix_cache = !options.disable_radix_cache,
      .enable_priority_scheduling = options.enable_priority_scheduling,
      .disable_priority_preemption = options.disable_priority_preemption,
      .schedule_low_priority_values_first =
          options.schedule_low_priority_values_first,
      .schedule_conservativeness = options.schedule_conservativeness,
      .enable_mixed_chunk = options.enable_mixed_chunk,
      .prefill_decode_interval = options.prefill_decode_interval,
      .priority_scheduling_preemption_threshold =
          options.priority_scheduling_preemption_threshold,
      .memory_fraction_static = options.mem_fraction_static,
      .speculative_algorithm = options.speculative_algorithm,
      .speculative_num_draft_tokens =
          options.speculative_num_draft_tokens,
      .speculative_num_steps = options.speculative_num_steps,
      .speculative_eagle_topk = options.speculative_eagle_topk,
      .speculative_adaptive = options.speculative_adaptive,
      .speculative_adaptive_config = options.speculative_adaptive_config,
      .speculative_adaptive_policy = options.speculative_adaptive_policy,
      .backend = options,
      .schedule = schedule_arguments(options),
      .reasoning_parser = options.reasoning_parser,
      .watchdog_timeout = options.watchdog_timeout,
  };
}


} // namespace qvac_grid
