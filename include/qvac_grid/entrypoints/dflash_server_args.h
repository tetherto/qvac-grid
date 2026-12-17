#pragma once

#include "qvac_grid/entrypoints/server_args.h"
#include "qvac_grid/speculative/dflash_draft_ring.h"
#include <functional>

namespace qvac_grid {
// Borrowed platform/checkpoint services for the DFlash launch hook. These are
// resolved platform facts, not additional CLI options. The hook owns no
// model, tokenizer, GPU resource or copy of ServerArgs.
struct DFlashResolutionContext {
  std::string device, platform_name;
  bool out_of_tree = false, supports_algorithm = false;
  bool attn_dp_enabled = false, enable_dp_lm_head = false;
  std::int64_t attn_cp_size = 1;
  bool dp_spec_prefill_coordination = false;
  // An absent backend differs from a supplied empty one, including plugin
  // fallback results. Keep that distinction across the borrowed boundary.
  std::optional<std::string> target_prefill_backend;
  std::optional<std::string> fallback_backend;
  std::string noncausal_mha_fallback_backend;
  std::function<bool(const std::string&)> supports_draft_backend;
  std::function<json::Value()> load_draft_config;
  // SGLANG_ENABLE_DFLASH_DRAFT_KV_RING: absent means enabled unless ineligible.
  std::optional<bool> draft_kv_ring_switch;
  DFlashDraftRingContext ring_context;
  // Optional service override for platform integration and component tests.
  std::function<std::optional<std::string>(const std::string&)> ring_unsupported_reason;
  std::function<void(const std::string&)> warning;
};

// DFlash server-argument resolution and its backend/window/ring helpers. The
// common speculative hook validates positive windows before dispatching here.
// No serving caller until the external-draft worker/factory is attached.
void resolve_dflash_server_args(ServerArgs&, const DFlashResolutionContext&);

// The DFlash attention-DP checks (CUDA or NPU, --enable-dp-lm-head, no context
// parallelism, coordination off). resolve_dflash_server_args runs them for a
// context that reports attention DP; launch resolution feeds the resolved DP
// layout after handle_data_parallelism, which runs before the speculative
// checks.
void validate_dflash_attention_data_parallel(const DFlashResolutionContext&);

// Resolve the DFLASH draft KV dtype.
// The draft flag overrides the target flag. "auto" follows the draft checkpoint's
// quantization config. Returns "auto" for compute dtype or "fp8_e4m3" for FA3 E4M3 KV.
std::string_view resolve_dflash_draft_kv_cache_dtype(const ServerArgs&, const json::Value& draft_config);
}  // namespace qvac_grid
