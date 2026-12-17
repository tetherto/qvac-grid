#include "qvac_grid/entrypoints/dflash_server_args.h"
#include "qvac_grid/speculative/dflash_utils.h"

#include <algorithm>
#include <cctype>
#include <iterator>
#include <limits>
#include <stdexcept>

namespace qvac_grid {
namespace {
bool mla_backend(const std::string& name) {
  return name == "cutedsl_mla" || name == "trtllm_mla";
}
bool supplied(const ServerArgs& args, std::string_view option) {
  return std::find(args.explicit_server_options.begin(),
      args.explicit_server_options.end(), option) != args.explicit_server_options.end();
}
bool set(const ServerArgs& args, std::string_view option, std::uint32_t value) {
  return value != 0 || supplied(args, option);
}
void warn(const DFlashResolutionContext& c, const std::string& text) {
  if (c.warning) c.warning(text);
}
std::uint32_t representable(std::int64_t value) {
  if (value < 0 || value > std::numeric_limits<std::uint32_t>::max())
    throw std::overflow_error("DFLASH block size exceeds native scheduler integer capacity");
  return static_cast<std::uint32_t>(value);
}
void resolve_backend(ServerArgs& args, const DFlashResolutionContext& c) {
  const bool explicit_backend = !args.speculative_draft_attention_backend.empty() ||
      supplied(args, "--speculative-draft-attention-backend");
  auto supported = [&](const std::string& backend) {
    if (c.out_of_tree) return c.supports_draft_backend(backend);
    if (mla_backend(backend)) {
      if (backend == "trtllm_mla" && !explicit_backend) return false;
      return parse_dflash_draft_config(c.load_draft_config()).is_mla;
    }
    // Accepted draft attention backends.
    for (const auto* name : {"flashinfer", "fa3", "fa4", "triton", "ascend", "trtllm_mha", "intel_xpu"})
      if (backend == name) return true;
    return false;
  };
  auto fallback = [&]() {
    if (c.out_of_tree && !c.fallback_backend)
      throw std::invalid_argument(c.platform_name + " must implement "
          "get_default_speculative_draft_attention_backend() to use DFLASH.");
    if (c.out_of_tree && !supported(*c.fallback_backend))
      throw std::invalid_argument(c.platform_name + " returned unsupported DFLASH draft attention backend '" +
          *c.fallback_backend + "' from get_default_speculative_draft_attention_backend().");
    if (!c.fallback_backend)
      throw std::logic_error("DFLASH platform did not supply its default draft attention backend");
    return *c.fallback_backend;
  };
  const auto selected = explicit_backend
      ? std::optional(args.speculative_draft_attention_backend) : c.target_prefill_backend;
  auto backend = selected.value_or("");
  if (!selected) backend = fallback();
  else if (!supported(backend)) {
    const auto replacement = fallback();
    warn(c, "DFLASH draft worker does not support attention_backend '" + backend + "' on " +
        c.platform_name + ". Falling back to '" + replacement + "'.");
    backend = replacement;
  } else if (backend == "trtllm_mha") {
    const auto config = c.load_draft_config();
    const auto* text = &config;
    if (config.is_object()) {
      const auto it = config.object().find("text_config");
      if (it != config.object().end() && it->second.is_object() && !it->second.object().empty())
        text = &it->second;
    }
    const auto types = get_dflash_layer_types(config);
    const auto* layers = text->is_object() && text->object().contains("num_hidden_layers")
        ? &text->at("num_hidden_layers") : nullptr;
    const bool sliding = types && !types->empty() && layers && layers->is_number() &&
        layers->number() == static_cast<double>(types->size()) &&
        std::all_of(types->begin(), types->end(), [](const auto& t) {
          return t.is_string() && t.string() == "sliding_attention";
        });
    const bool causal = text->is_object() && text->object().contains("is_causal") &&
        text->at("is_causal").is_boolean() && text->at("is_causal").boolean();
    if (parse_dflash_draft_config(config).is_mla) {
      warn(c, "MLA drafts cannot use 'trtllm_mha'; using 'flashinfer'.");
      backend = "flashinfer";
    } else if (!sliding && !causal) {
      backend = fallback();
      if (!c.out_of_tree && !c.noncausal_mha_fallback_backend.empty())
        backend = c.noncausal_mha_fallback_backend;
      warn(c, "DFLASH only enables 'trtllm_mha' when all layers use sliding attention "
          "or the draft is explicitly causal; falling back to '" + backend + "'.");
    }
  }
  args.speculative_draft_attention_backend = backend;
}
}  // namespace

void validate_dflash_attention_data_parallel(const DFlashResolutionContext& c) {
  if (!c.attn_dp_enabled || c.device == "npu") return;
  if (!c.device.starts_with("cuda")) throw std::invalid_argument("DFLASH with dp attention requires CUDA or NPU.");
  if (!c.enable_dp_lm_head) throw std::invalid_argument("DFLASH with dp attention requires --enable-dp-lm-head.");
  if (c.attn_cp_size != 1) throw std::invalid_argument("DFLASH with dp attention does not support context parallel.");
  if (c.dp_spec_prefill_coordination)
    throw std::invalid_argument("DFLASH with dp attention requires SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION=0.");
}

void resolve_dflash_server_args(ServerArgs& args, const DFlashResolutionContext& c) {
  const bool cuda = c.device.starts_with("cuda");
  if (!(c.out_of_tree ? c.supports_algorithm : cuda || c.device == "npu" || c.device == "xpu"))
    throw std::invalid_argument("DFLASH speculative decoding is not supported by " +
        c.platform_name + " on device '" + c.device + "'.");
  validate_dflash_attention_data_parallel(c);
  if (args.pp_size != 1)
    throw std::invalid_argument("Currently DFLASH speculative decoding only supports pp_size == 1.");
  if (args.speculative_draft_model_path.empty() &&
      !supplied(args, "--speculative-draft-model-path"))
    throw std::invalid_argument("DFLASH speculative decoding requires setting --speculative-draft-model-path.");
  if (set(args, "--speculative-num-steps", args.speculative_num_steps) && args.speculative_num_steps != 1)
    warn(c, "DFLASH only supports speculative_num_steps == 1; overriding speculative_num_steps=" +
        std::to_string(args.speculative_num_steps) + " to 1.");
  args.speculative_num_steps = 1;
  if (set(args, "--speculative-eagle-topk", args.speculative_eagle_topk) && args.speculative_eagle_topk != 1)
    warn(c, "DFLASH only supports speculative_eagle_topk == 1; overriding speculative_eagle_topk=" +
        std::to_string(args.speculative_eagle_topk) + " to 1.");
  args.speculative_eagle_topk = 1;
  bool has_tokens = set(args, "--speculative-num-draft-tokens", args.speculative_num_draft_tokens);
  if (const auto block = args.speculative_dflash_block_size) {
    if (*block <= 0)
      throw std::invalid_argument("DFLASH requires --speculative-dflash-block-size to be positive, got " +
          std::to_string(*block) + ".");
    if (has_tokens && args.speculative_num_draft_tokens != *block)
      throw std::invalid_argument("Both --speculative-num-draft-tokens and --speculative-dflash-block-size are set "
          "but they differ. For DFLASH they must match. speculative_num_draft_tokens=" +
          std::to_string(args.speculative_num_draft_tokens) + ", speculative_dflash_block_size=" +
          std::to_string(*block) + ".");
    args.speculative_num_draft_tokens = representable(*block);
    has_tokens = true;
  }
  if (!has_tokens) {
    std::optional<std::int64_t> inferred;
    try { inferred = parse_dflash_draft_config(c.load_draft_config()).resolve_block_size(); }
    catch (const std::exception& e) {
      warn(c, "Failed to infer DFLASH block_size from draft model config; defaulting "
          "speculative_num_draft_tokens to 16. Error: " + std::string(e.what()));
    }
    if (!inferred) {
      inferred = 16;
      warn(c, "speculative_num_draft_tokens is not set; defaulting to 16 for DFLASH.");
    }
    args.speculative_num_draft_tokens = representable(*inferred);
  }
  if (args.speculative_draft_window_size && *args.speculative_draft_window_size < args.speculative_num_draft_tokens)
    throw std::invalid_argument("--speculative-draft-window-size must be >= "
        "--speculative-num-draft-tokens (block_size). window_size=" +
        std::to_string(*args.speculative_draft_window_size) + ", block_size=" +
        std::to_string(args.speculative_num_draft_tokens) + ".");
  resolve_backend(args, c);
  const auto& backend = args.speculative_draft_attention_backend;
  if (args.speculative_draft_window_size && mla_backend(backend)) {
    const auto config = c.load_draft_config();
    if (parse_dflash_draft_config(config).is_mla) {
      const auto types = get_dflash_layer_types(config);
      if (types && std::any_of(types->begin(), types->end(), [](const auto& t) {
            return t.is_string() && t.string() == "sliding_attention";
          }))
        throw std::invalid_argument("--speculative-draft-window-size is not supported for an MLA draft "
            "with sliding-window layers on " + backend + ": the backend applies the draft's own window.");
    }
  }
  if (c.draft_kv_ring_switch.value_or(true)) {
    const auto reason = c.ring_unsupported_reason ? c.ring_unsupported_reason(backend)
        : draft_kv_ring_unsupported_reason(c.load_draft_config, backend, c.ring_context);
    if (!reason) args.speculative_dflash_draft_kv_ring = true;
    else if (c.draft_kv_ring_switch)
      throw std::invalid_argument("SGLANG_ENABLE_DFLASH_DRAFT_KV_RING=1, but " + *reason + ".");
  }
  if (args.max_running_requests_unresolved) {
    args.max_running_requests = 48;
    args.max_running_requests_unresolved = false;
    warn(c, "Max running requests is reset to 48 for speculative decoding. You can override "
        "this by explicitly setting --max-running-requests.");
  }
}

std::string_view resolve_dflash_draft_kv_cache_dtype(const ServerArgs& args, const json::Value& draft_config) {
  const bool from_flag = args.speculative_draft_kv_cache_dtype.has_value();
  const auto& requested = from_flag ? *args.speculative_draft_kv_cache_dtype : args.kv_cache_dtype;
  // Accepted KV cache dtype values.
  static constexpr std::string_view known[] = {"auto", "fp8_e5m2", "fp8_e4m3", "mxfp8",
                                               "bf16", "bfloat16", "nvfp4", "fp4_mx_block16"};
  if (std::find(std::begin(known), std::end(known), requested) == std::end(known))
    throw std::invalid_argument("Unsupported kv_cache_dtype: " + requested + ".");
  bool compute_dtype = requested == "bf16" || requested == "bfloat16" ||
      args.speculative_draft_attention_backend == "fa4";
  if (requested == "auto") {
    // quant_config.kv_cache_quant_algo of the draft checkpoint.
    std::string algorithm;
    if (draft_config.is_object()) {
      const auto& root = draft_config.object();
      const auto quant = root.find("quantization_config");
      if (quant != root.end() && quant->second.is_object()) {
        const auto& q = quant->second.object();
        const auto it = q.find("kv_cache_quant_algo");
        if (it != q.end() && it->second.is_string()) algorithm = it->second.string();
      }
    }
    std::transform(algorithm.begin(), algorithm.end(), algorithm.begin(),
        [](unsigned char ch) { return static_cast<char>(std::toupper(ch)); });
    compute_dtype = compute_dtype || algorithm != "FP8";
  }
  if (compute_dtype) return "auto";
  if (args.speculative_draft_attention_backend == "fa3" &&
      (requested == "fp8_e4m3" || requested == "auto")) return "fp8_e4m3";
  throw std::invalid_argument("DFLASH draft KV cache dtype '" + requested + "' (from " +
        (from_flag ? "--speculative-draft-kv-cache-dtype" : "--kv-cache-dtype") +
        ") is unsupported with draft attention backend '" + args.speculative_draft_attention_backend + "'. "
        "Pass --speculative-draft-kv-cache-dtype bf16.");
}
}  // namespace qvac_grid
