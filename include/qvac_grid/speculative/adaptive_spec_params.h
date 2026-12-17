#pragma once

// Adaptive speculative decoding: per-batch-size slots adjust the EAGLE chain's
// speculative_num_steps from observed acceptance; the controller switches the
// worker between runtime states prebuilt for every candidate step count.
// CUDA-free: the worker owns graphs and buffers behind AdaptiveSpecWorker.

#include "qvac_grid/utils/json.h"

#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace qvac_grid {

// DEFAULT_ADAPTIVE_CONFIG.
[[nodiscard]] json::Value default_adaptive_config();

// adaptive_unsupported_reason for the native resolved arguments: algorithm
// after alias resolution (NEXTN -> EAGLE), the eagle top-k (0 = unset) and
// whether attention DP is on (--attn-dp-size > 1). Platform workers,
// multi-layer EAGLE, two-batch overlap and PD multiplexing have no native
// configuration, so nothing here refuses them.
[[nodiscard]] std::optional<std::string> adaptive_unsupported_reason(
    std::string_view speculative_algorithm, std::uint32_t speculative_eagle_topk,
    bool attn_dp_enabled = false);

// load_adaptive_config: the whole config and its integer-string BS entries.
struct AdaptiveConfig {
  json::Value config;
  std::map<std::int64_t, json::Value> bs_entries;
};
[[nodiscard]] AdaptiveConfig load_adaptive_config(const std::filesystem::path& path = {});
[[nodiscard]] AdaptiveConfig parse_adaptive_config(const json::Value& config);
// resolve_candidate_steps_from_config: union of every slot's candidates.
[[nodiscard]] std::vector<std::int64_t> resolve_candidate_steps_from_config(
    const std::filesystem::path& path = {});

// max_speculative_num_draft_tokens: adaptive states need max(steps) + 1
// draft slots (topk 1); pools, buffers and KV reservations size for it.
[[nodiscard]] std::int64_t max_speculative_num_draft_tokens(
    bool adaptive, const std::filesystem::path& config, std::int64_t configured);

// AdaptiveStepSlot: EMA of accepted drafts; target steps probe one beyond it.
class AdaptiveStepSlot {
 public:
  // cfg = {**config, **entry}: top-level knobs, overridden per slot.
  AdaptiveStepSlot(std::int64_t initial_steps, const json::Value::Object& cfg);
  bool update(std::span<const std::int64_t> num_correct_drafts_per_req);
  [[nodiscard]] std::int64_t current_steps() const noexcept { return current_steps_; }
  [[nodiscard]] double ema_accept_len() const noexcept { return ema_accept_len_; }
  [[nodiscard]] const std::vector<std::int64_t>& candidate_steps() const noexcept { return candidate_steps_; }

 private:
  bool recompute_params();
  bool apply_target_steps(std::int64_t old_steps, std::int64_t target);
  std::vector<std::int64_t> candidate_steps_;
  double ema_alpha_, update_interval_, warmup_batches_;
  double down_hysteresis_, up_hysteresis_, ceiling_coeff_;
  std::int64_t current_steps_ = 0;
  double ema_accept_len_ = 0;
  std::int64_t batch_count_ = 0;
};

// AdaptiveSpecPolicy: the interface AdaptiveController selects states through.
class AdaptiveSpecPolicy {
 public:
  virtual ~AdaptiveSpecPolicy() = default;
  [[nodiscard]] virtual std::vector<std::int64_t> candidate_steps() const = 0;
  virtual void set_cuda_graph_bs(std::optional<std::vector<std::int64_t>> cuda_graph_bs) = 0;
  [[nodiscard]] virtual std::int64_t get_steps_for_batch(std::int64_t batch_size) = 0;
  // Returns the new step when a switch is warranted.
  virtual std::optional<std::int64_t> on_verify_complete(
      std::span<const std::int64_t> num_correct_drafts_per_req, std::int64_t batch_size) = 0;
  [[nodiscard]] virtual std::optional<std::vector<std::int64_t>> cuda_graph_bs_for_step(
      std::int64_t step) const = 0;
  // The worker also knows the verified round's own step count, which under
  // overlap can differ from the step chosen for the batch now launching.
  virtual std::optional<std::int64_t> on_round_complete(
      std::span<const std::int64_t> num_correct_drafts_per_req, std::int64_t batch_size,
      std::int64_t /*round_steps*/) {
    return on_verify_complete(num_correct_drafts_per_req, batch_size);
  }
};

// AdaptiveSpeculativeParams: routes a batch size to its per-BS slot.
class AdaptiveSpeculativeParams final : public AdaptiveSpecPolicy {
 public:
  AdaptiveSpeculativeParams(std::int64_t initial_steps, const AdaptiveConfig& config);
  [[nodiscard]] std::vector<std::int64_t> candidate_steps() const override;
  void set_cuda_graph_bs(std::optional<std::vector<std::int64_t>> cuda_graph_bs) override;
  [[nodiscard]] std::int64_t get_steps_for_batch(std::int64_t batch_size) override;
  std::optional<std::int64_t> on_verify_complete(
      std::span<const std::int64_t> num_correct_drafts_per_req, std::int64_t batch_size) override;
  [[nodiscard]] std::optional<std::vector<std::int64_t>> cuda_graph_bs_for_step(
      std::int64_t step) const override;
  [[nodiscard]] const AdaptiveStepSlot& slot_for_batch(std::int64_t batch_size) const;

 private:
  [[nodiscard]] std::int64_t pad_to_cuda_graph_bs(std::int64_t batch_size) const;
  [[nodiscard]] std::int64_t find_closest_bs(std::int64_t target) const;
  std::vector<std::int64_t> bs_list_;
  std::map<std::int64_t, AdaptiveStepSlot> slots_;
  std::optional<std::vector<std::int64_t>> cuda_graph_bs_;
};

// With --speculative-adaptive-mode cost, each batch takes the step count that
// maximises expected committed tokens per unit time,
//   (E[accepted | k] + 1) / round_ms(bucket(batch), k),
// from a per-GPU table of measured draft+verify+extend graph times and the
// per-token acceptance p estimated from every verified request: with
// geometric acceptance E[accepted | k] = p + p^2 + ... + p^k, and p is the
// EMA ratio of accepted drafts to accepted drafts plus rejections (a row
// that accepted fewer than k drafts rejected one). After `probe_interval`
// rounds at zero steps the smallest positive candidate runs once, so p
// tracks the workload while drafting is off.
struct SpeculativeCostTable {
  // round_ms[steps][graph batch size]
  std::map<std::int64_t, std::map<std::int64_t, double>> round_ms;
  [[nodiscard]] json::Value to_json() const;
  static SpeculativeCostTable from_json(const json::Value&);
};
// Package data `speculative_costs` (next to the autotune tables):
// {"tables": [{"match": {...}, "round_ms": {...}}]}. The one table whose
// every `match` field equals the runtime's (GPU name, TP size, checkpoint
// shape) applies; none matching returns nullopt, two reject.
[[nodiscard]] std::optional<SpeculativeCostTable> select_speculative_cost_table(
    const json::Value& data, const json::Value::Object& runtime);
struct CostPolicyOptions {
  double ema_alpha = 0.2;
  double initial_acceptance = 0.5;
  std::int64_t probe_interval = 64;
};
class CostAdaptiveParams final : public AdaptiveSpecPolicy {
 public:
  // The config's per-batch-size slots bound each batch's candidates (and so
  // the states and graph buckets captured) exactly as in
  // AdaptiveSpeculativeParams; within a slot the cost model picks.
  CostAdaptiveParams(std::int64_t initial_steps, const AdaptiveConfig& config,
                     SpeculativeCostTable costs, CostPolicyOptions options = {});
  [[nodiscard]] std::vector<std::int64_t> candidate_steps() const override { return candidates_; }
  void set_cuda_graph_bs(std::optional<std::vector<std::int64_t>> cuda_graph_bs) override;
  [[nodiscard]] std::int64_t get_steps_for_batch(std::int64_t batch_size) override;
  std::optional<std::int64_t> on_verify_complete(
      std::span<const std::int64_t> num_correct_drafts_per_req, std::int64_t batch_size) override;
  [[nodiscard]] std::optional<std::vector<std::int64_t>> cuda_graph_bs_for_step(
      std::int64_t step) const override;
  std::optional<std::int64_t> on_round_complete(
      std::span<const std::int64_t> num_correct_drafts_per_req, std::int64_t batch_size,
      std::int64_t round_steps) override;
  [[nodiscard]] double acceptance() const noexcept { return accepted_ / std::max(accepted_ + rejected_, 1e-9); }
  // The step count the table and p choose for a batch (no probing).
  [[nodiscard]] std::int64_t best_steps(std::int64_t batch_size) const;
  void set_costs(SpeculativeCostTable costs) { costs_ = std::move(costs); }

 private:
  [[nodiscard]] std::int64_t bucket(std::int64_t batch_size) const;
  [[nodiscard]] const std::vector<std::int64_t>& slot(std::int64_t padded) const;
  std::vector<std::int64_t> candidates_;
  std::map<std::int64_t, std::vector<std::int64_t>> slots_;
  SpeculativeCostTable costs_;
  CostPolicyOptions options_;
  std::optional<std::vector<std::int64_t>> cuda_graph_bs_;
  double accepted_, rejected_;
  std::int64_t last_steps_, zero_rounds_ = 0;
};

// AdaptiveSpecWorker protocol: the worker builds one runtime state (graphs,
// attention plans and buffers) per step count and applies one atomically.
class AdaptiveSpecWorker {
 public:
  virtual ~AdaptiveSpecWorker() = default;
  [[nodiscard]] virtual std::int64_t speculative_num_steps() const = 0;
  virtual void build_adaptive_runtime_state(
      std::int64_t speculative_num_steps, std::int64_t speculative_num_draft_tokens,
      const std::optional<std::vector<std::int64_t>>& cuda_graph_bs) = 0;
  virtual void apply_runtime_state(std::int64_t speculative_num_steps) = 0;
};

// AdaptiveController: owns the policy and switches the worker's state.
class AdaptiveController {
 public:
  AdaptiveController(AdaptiveSpecWorker& worker, std::unique_ptr<AdaptiveSpecPolicy> policy);
  [[nodiscard]] std::vector<std::int64_t> candidate_steps() const { return policy_->candidate_steps(); }
  // register(): the worker's startup state needs no rebuild.
  void register_state(std::int64_t steps) { states_.insert(steps); }
  void init_states(std::optional<std::vector<std::int64_t>> cuda_graph_bs);
  void activate_step_by_batch(std::int64_t batch_size);
  void on_verify_complete(std::span<const std::int64_t> num_correct_drafts_per_req,
                          std::int64_t batch_size, std::int64_t round_steps);
  [[nodiscard]] AdaptiveSpecPolicy& policy() { return *policy_; }

 private:
  void activate(std::int64_t speculative_num_steps);
  AdaptiveSpecWorker& worker_;
  std::unique_ptr<AdaptiveSpecPolicy> policy_;
  std::set<std::int64_t> states_;
};

}  // namespace qvac_grid
