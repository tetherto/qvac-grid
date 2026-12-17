#pragma once

#include "qvac_grid/entrypoints/server_args.h"
#include "qvac_grid/model_loader/model_config.h"
#include <functional>
#include <optional>

namespace qvac_grid {
struct ModelDefaultsGpu {
  int compute_major = 0, compute_minor = 0;
  std::string device_name;
  std::uint64_t memory_bytes = 0;
};
struct ModelDefaultsEntry {
  std::string id, architecture, source;
  std::vector<std::size_t> tp_sizes; // Empty means any TP size.
  std::string model_type;
  json::Value quantization, gpu = json::Value(json::Value::Object{}), values;
  json::Value adaptive_values = json::Value(json::Value::Object{});
  // Values per attention-DP rank: an attention-DP launch gets the value times
  // --attn-dp-size, which the DP split divides back to each rank. Only
  // --chunked-prefill-size is accepted.
  json::Value attn_dp_rank_values = json::Value(json::Value::Object{});
  // Qualified combination of speculative algorithm, DP layout, expert runner and pool.
  json::Value speculative_expert_layout;
  // Layout flags (tp_size, optional attn_dp_size, ep_size and enable_dp_lm_head) the
  // entry supplies when the launch omits them; null when absent.
  json::Value launch_layout;
  std::size_t specificity = 0;
};
// CPU-only catalog validation and matching. Device facts are injected in tests.
std::vector<ModelDefaultsEntry> load_model_defaults(const std::filesystem::path& directory);
bool has_model_defaults(const std::vector<ModelDefaultsEntry>& entries,
                        const ModelConfig& model, std::size_t tp);
// Whether an entry with a launch layout matches the checkpoint at that
// layout's TP size (devices not checked).
bool has_launch_layout_defaults(const std::vector<ModelDefaultsEntry>& entries,
                                const ModelConfig& model);
// Launch-layout defaults, resolved before the adapter overrides and entry
// matching. The most specific entry whose checkpoint selectors match and whose
// gpu selector matches at least its tp_size visible devices (counted from
// --base-gpu-id; `devices` lists them in order) supplies each layout flag the
// launch omits. An exact_device_count layout also matches its TP size against
// the requested TP group or, with no explicit size, the visible device count.
// An explicit layout flag, under any alias, wins; the entry's
// attention-DP values apply only at its TP size, and --enable-dp-lm-head only
// with attention DP. Expert size applies at the entry's TP size and, when
// specified, its attention DP size. Applied flags are logged and recorded in
// applied_model_defaults.
void apply_launch_layout_defaults(ServerArgs& args, const ModelConfig& model,
                                  const std::vector<ModelDefaultsGpu>& devices,
                                  const std::vector<ModelDefaultsEntry>& entries);
// Why the launch, with the catalog's values applied, cannot serve its
// speculative algorithm (nullopt: it can). Catalog defaults never make an
// explicit launch fail: a catalog-supplied algorithm the check refuses is
// withdrawn together with the entry's other --speculative-* values.
using SpeculativeDefaultCheck = std::function<std::optional<std::string>(const ServerArgs&)>;
// The flags, among those the launch (with the catalog's values applied) sets,
// that its parallel layout or other flags rule out. A catalog-supplied one is
// withdrawn, for the same reason; an explicit one keeps its rejection.
using LayoutDefaultCheck = std::function<std::vector<std::string>(const ServerArgs&)>;
void apply_model_defaults(ServerArgs& args, const ModelConfig& model,
                          const std::vector<ModelDefaultsGpu>& devices,
                          const std::vector<ModelDefaultsEntry>& entries,
                          const SpeculativeDefaultCheck& speculation_unsupported = {},
                          const LayoutDefaultCheck& layout_unsupported = {});
// Reads shipped data and queries CUDA device metadata without creating a context.
void resolve_launch_layout_defaults(ServerArgs& args, const ModelConfig& model);
void resolve_model_defaults(ServerArgs& args, const ModelConfig& model,
                            const SpeculativeDefaultCheck& speculation_unsupported = {},
                            const LayoutDefaultCheck& layout_unsupported = {});
} // namespace qvac_grid
