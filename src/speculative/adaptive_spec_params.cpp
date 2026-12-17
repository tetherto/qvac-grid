#include "qvac_grid/speculative/adaptive_spec_params.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <iterator>
#include <sstream>
#include <stdexcept>

namespace qvac_grid {
namespace {

bool all_digits(const std::string& key) {
  return !key.empty() && std::all_of(key.begin(), key.end(),
                                     [](unsigned char c) { return c >= '0' && c <= '9'; });
}

double knob(const json::Value::Object& cfg, std::string_view key, double fallback) {
  const auto it = cfg.find(key);
  if (it == cfg.end()) return fallback;
  if (!it->second.is_number())
    throw std::invalid_argument("adaptive speculative config: " + std::string(key) +
                                " must be a number");
  return it->second.number();
}

std::string format_steps(const std::vector<std::int64_t>& steps) {
  std::string text = "[";
  for (std::size_t i = 0; i < steps.size(); ++i)
    text += (i ? ", " : "") + std::to_string(steps[i]);
  return text + "]";
}

// Scalar JSON equality (strings, booleans, numbers by value).
bool http_json_like_equal(const json::Value& a, const json::Value& b) {
  if (a.is_string() && b.is_string()) return a.string() == b.string();
  if (a.is_boolean() && b.is_boolean()) return a.boolean() == b.boolean();
  if (a.is_number() && b.is_number()) return a.number() == b.number();
  return false;
}

}  // namespace

json::Value default_adaptive_config() {
  return json::parse(R"({
    "1": {"candidate_steps": [1, 3, 5, 7], "up_hysteresis": 0.0, "down_hysteresis": -0.25, "ceiling_coeff": 0},
    "8": {"candidate_steps": [0, 1, 3], "up_hysteresis": 0.0, "down_hysteresis": 0.0, "ceiling_coeff": 0},
    "32": {"candidate_steps": [0, 1], "up_hysteresis": 0.0, "down_hysteresis": 0.0, "ceiling_coeff": 0},
    "64": {"candidate_steps": [0], "up_hysteresis": 0.0, "down_hysteresis": 0.0, "ceiling_coeff": 0}
  })");
}

std::optional<std::string> adaptive_unsupported_reason(std::string_view algorithm,
                                                       std::uint32_t topk, bool attn_dp_enabled) {
  if (algorithm != "EAGLE" && algorithm != "EAGLE3")
    return "speculative_algorithm=" + std::string(algorithm) +
           " (only EAGLE/EAGLE3 are supported)";
  if (topk != 0 && topk != 1)
    return "speculative_eagle_topk=" + std::to_string(topk) + " (only topk=1 is supported)";
  if (attn_dp_enabled)
    return "attention DP is not supported "
           "(adaptive tier decisions are not synchronized across DP ranks)";
  return std::nullopt;
}

AdaptiveConfig parse_adaptive_config(const json::Value& config) {
  if (!config.is_object())
    throw std::invalid_argument("speculative_adaptive_config must be a JSON object");
  AdaptiveConfig result{config, {}};
  std::vector<std::string> keys;
  for (const auto& [key, entry] : config.object()) {
    keys.push_back(key);
    if (!all_digits(key)) continue;
    if (!entry.is_object())
      throw std::invalid_argument("BS " + key + ": entry must be a JSON object");
    const auto& object = entry.object();
    const auto steps = object.find("candidate_steps");
    bool valid = steps != object.end() && steps->second.is_array() &&
                 !steps->second.array().empty();
    if (valid)
      for (const auto& step : steps->second.array())
        valid = valid && step.is_integer() && step.integer() >= 0;
    if (!valid)
      throw std::invalid_argument("BS " + key +
                                  ": candidate_steps must be a list of non-negative ints");
    result.bs_entries.emplace(std::stoll(key), entry);
  }
  if (result.bs_entries.empty()) {
    std::string listed;
    for (const auto& key : keys) listed += (listed.empty() ? "'" : ", '") + key + "'";
    throw std::invalid_argument(
        "speculative_adaptive_config must contain at least one integer-string BS key, "
        "e.g. {\"1\": {\"candidate_steps\": [1,3,7]}}. Got keys: [" + listed + "]");
  }
  return result;
}

AdaptiveConfig load_adaptive_config(const std::filesystem::path& path) {
  if (path.empty()) return parse_adaptive_config(default_adaptive_config());
  std::ifstream input(path);
  if (!input)
    throw std::invalid_argument("cannot read --speculative-adaptive-config " + path.string());
  std::ostringstream text;
  text << input.rdbuf();
  return parse_adaptive_config(json::parse(text.str()));
}

std::vector<std::int64_t> resolve_candidate_steps_from_config(const std::filesystem::path& path) {
  std::set<std::int64_t> steps;
  for (const auto& [bs, entry] : load_adaptive_config(path).bs_entries)
    for (const auto& step : entry.at("candidate_steps").array()) steps.insert(step.integer());
  return {steps.begin(), steps.end()};
}

std::int64_t max_speculative_num_draft_tokens(bool adaptive, const std::filesystem::path& config,
                                              std::int64_t configured) {
  if (!adaptive) return configured;
  return std::max(configured, resolve_candidate_steps_from_config(config).back() + 1);
}

AdaptiveStepSlot::AdaptiveStepSlot(std::int64_t initial_steps, const json::Value::Object& cfg) {
  std::set<std::int64_t> unique;
  for (const auto& step : cfg.at("candidate_steps").array()) unique.insert(step.integer());
  if (unique.empty()) throw std::invalid_argument("candidate_steps must have at least 1 value");
  candidate_steps_.assign(unique.begin(), unique.end());
  ema_alpha_ = knob(cfg, "ema_alpha", 0.2);
  update_interval_ = knob(cfg, "update_interval", 5);
  warmup_batches_ = knob(cfg, "warmup_batches", 10);
  down_hysteresis_ = knob(cfg, "down_hysteresis", -0.25);
  up_hysteresis_ = knob(cfg, "up_hysteresis", 0.0);
  ceiling_coeff_ = knob(cfg, "ceiling_coeff", 0);
  current_steps_ = unique.count(initial_steps)
                       ? initial_steps
                       : candidate_steps_[candidate_steps_.size() / 2];
  // Neutral starting point: current steps - 1.
  ema_accept_len_ = static_cast<double>(current_steps_ - 1);
}

bool AdaptiveStepSlot::update(std::span<const std::int64_t> accepted) {
  if (accepted.empty()) return false;
  if (current_steps_ > 0) {
    double sum = 0;
    for (const auto value : accepted) sum += static_cast<double>(value);
    const double batch_avg = sum / static_cast<double>(accepted.size());
    ema_accept_len_ = (1 - ema_alpha_) * ema_accept_len_ + ema_alpha_ * batch_avg;
  }
  ++batch_count_;
  const double count = static_cast<double>(batch_count_);
  if (count <= warmup_batches_) return false;
  if (update_interval_ == 0) throw std::invalid_argument("adaptive update_interval must be nonzero");
  // Python float modulo: the sign follows the divisor.
  double remainder = std::fmod(count - warmup_batches_, update_interval_);
  if (remainder != 0 && ((remainder < 0) != (update_interval_ < 0))) remainder += update_interval_;
  if (remainder != 0) return false;
  return recompute_params();
}

bool AdaptiveStepSlot::recompute_params() {
  const std::int64_t old_steps = current_steps_;
  const auto position = std::find(candidate_steps_.begin(), candidate_steps_.end(), old_steps);
  std::size_t index = static_cast<std::size_t>(std::distance(candidate_steps_.begin(), position));
  const std::size_t old_index = index;
  // Probe the smallest positive step after a zero-step nospec interval.
  if (old_steps == 0) {
    index = std::min(index + 1, candidate_steps_.size() - 1);
    const std::int64_t target = candidate_steps_[index];
    if (target > 0 && ema_accept_len_ < 0) ema_accept_len_ = static_cast<double>(target - 1);
    return apply_target_steps(old_steps, target);
  }
  while (index > 0) {
    const std::int64_t previous = candidate_steps_[index - 1];
    // A zero-step candidate disables drafting; zero accepted drafts reach it.
    double drop_threshold = previous == 0 ? 0.5 : static_cast<double>(previous) - 0.5;
    drop_threshold += down_hysteresis_;
    if (ema_accept_len_ <= drop_threshold) --index;
    else break;
  }
  if (index >= old_index) {
    while (index + 1 < candidate_steps_.size()) {
      const double rise_threshold =
          static_cast<double>(candidate_steps_[index]) - 0.5 + up_hysteresis_;
      if (ema_accept_len_ > rise_threshold) ++index;
      else break;
    }
  }
  std::int64_t target = candidate_steps_[index];
  // The EMA ceiling only caps downward; it never blocks a step-up.
  if (ceiling_coeff_ > 0) {
    const auto ceiling = std::max<std::int64_t>(
        1, static_cast<std::int64_t>(std::ceil(ema_accept_len_ * ceiling_coeff_)));
    if (target > ceiling && target <= old_steps) {
      while (index > 0 && candidate_steps_[index] > ceiling) --index;
      target = candidate_steps_[index];
    }
  }
  return apply_target_steps(old_steps, target);
}

bool AdaptiveStepSlot::apply_target_steps(std::int64_t old_steps, std::int64_t target) {
  if (target == old_steps) return false;
  current_steps_ = target;
  std::ostringstream message;
  message.setf(std::ios::fixed);
  message.precision(2);
  message << "Adaptive spec params updated: steps " << old_steps << " -> " << target
          << " (ema_accept_len=" << ema_accept_len_ << ")\n";
  std::cerr << message.str();
  return true;
}

AdaptiveSpeculativeParams::AdaptiveSpeculativeParams(std::int64_t initial_steps,
                                                     const AdaptiveConfig& config) {
  for (const auto& [bs, entry] : config.bs_entries) {
    json::Value::Object merged = config.config.object();
    for (const auto& [key, value] : entry.object()) merged.insert_or_assign(key, value);
    bs_list_.push_back(bs);
    slots_.emplace(bs, AdaptiveStepSlot(initial_steps, merged));
  }
  const auto& first = slots_.begin()->second;
  std::cerr << "AdaptiveSpeculativeParams initialized: steps=" << first.current_steps()
            << ", candidate_steps=" << format_steps(first.candidate_steps()) << '\n';
}

std::vector<std::int64_t> AdaptiveSpeculativeParams::candidate_steps() const {
  std::set<std::int64_t> steps;
  for (const auto& [bs, slot] : slots_)
    steps.insert(slot.candidate_steps().begin(), slot.candidate_steps().end());
  return {steps.begin(), steps.end()};
}

void AdaptiveSpeculativeParams::set_cuda_graph_bs(
    std::optional<std::vector<std::int64_t>> cuda_graph_bs) {
  if (cuda_graph_bs && !cuda_graph_bs->empty()) {
    std::sort(cuda_graph_bs->begin(), cuda_graph_bs->end());
    cuda_graph_bs_ = std::move(cuda_graph_bs);
  } else {
    cuda_graph_bs_.reset();
  }
}

std::int64_t AdaptiveSpeculativeParams::get_steps_for_batch(std::int64_t batch_size) {
  return slot_for_batch(batch_size).current_steps();
}

std::optional<std::int64_t> AdaptiveSpeculativeParams::on_verify_complete(
    std::span<const std::int64_t> accepted, std::int64_t batch_size) {
  auto& slot = slots_.at(find_closest_bs(pad_to_cuda_graph_bs(batch_size)));
  if (slot.update(accepted)) return slot.current_steps();
  return std::nullopt;
}

std::optional<std::vector<std::int64_t>> AdaptiveSpeculativeParams::cuda_graph_bs_for_step(
    std::int64_t step) const {
  if (!cuda_graph_bs_) return std::nullopt;
  std::vector<std::int64_t> result;
  for (const auto bs : *cuda_graph_bs_) {
    const auto& steps = slots_.at(find_closest_bs(bs)).candidate_steps();
    if (std::find(steps.begin(), steps.end(), step) != steps.end()) result.push_back(bs);
  }
  return result;
}

const AdaptiveStepSlot& AdaptiveSpeculativeParams::slot_for_batch(std::int64_t batch_size) const {
  return slots_.at(find_closest_bs(pad_to_cuda_graph_bs(batch_size)));
}

std::int64_t AdaptiveSpeculativeParams::pad_to_cuda_graph_bs(std::int64_t batch_size) const {
  if (!cuda_graph_bs_) return batch_size;
  const auto it = std::lower_bound(cuda_graph_bs_->begin(), cuda_graph_bs_->end(), batch_size);
  return it != cuda_graph_bs_->end() ? *it : batch_size;
}

std::int64_t AdaptiveSpeculativeParams::find_closest_bs(std::int64_t target) const {
  const auto it = std::upper_bound(bs_list_.begin(), bs_list_.end(), target);
  const auto index = std::max<std::ptrdiff_t>(0, std::distance(bs_list_.begin(), it) - 1);
  return bs_list_[static_cast<std::size_t>(index)];
}

json::Value SpeculativeCostTable::to_json() const {
  json::Value::Object steps;
  for (const auto& [k, buckets] : round_ms) {
    json::Value::Object row;
    for (const auto& [bs, ms] : buckets) row.emplace(std::to_string(bs), json::Value(ms));
    steps.emplace(std::to_string(k), json::Value(std::move(row)));
  }
  return json::Value(std::move(steps));
}

SpeculativeCostTable SpeculativeCostTable::from_json(const json::Value& value) {
  SpeculativeCostTable table;
  for (const auto& [k, buckets] : value.object()) {
    if (!all_digits(k)) throw std::invalid_argument("speculative cost table step key must be an integer");
    for (const auto& [bs, ms] : buckets.object()) {
      if (!all_digits(bs) || !ms.is_number() || !(ms.number() > 0))
        throw std::invalid_argument("speculative cost table entries must be positive milliseconds");
      table.round_ms[std::stoll(k)][std::stoll(bs)] = ms.number();
    }
  }
  return table;
}

std::optional<SpeculativeCostTable> select_speculative_cost_table(
    const json::Value& data, const json::Value::Object& runtime) {
  std::optional<SpeculativeCostTable> selected;
  for (const auto& table : data.at("tables").array()) {
    bool matches = true;
    for (const auto& [key, value] : table.at("match").object()) {
      const auto found = runtime.find(key);
      matches = matches && found != runtime.end() &&
                http_json_like_equal(found->second, value);
    }
    if (!matches) continue;
    if (selected) throw std::invalid_argument("two speculative cost tables match this runtime");
    selected = SpeculativeCostTable::from_json(table.at("round_ms"));
  }
  return selected;
}

CostAdaptiveParams::CostAdaptiveParams(std::int64_t initial_steps, const AdaptiveConfig& config,
                                       SpeculativeCostTable costs, CostPolicyOptions options)
    : costs_(std::move(costs)), options_(options) {
  std::set<std::int64_t> all;
  for (const auto& [bs, entry] : config.bs_entries) {
    std::set<std::int64_t> steps;
    for (const auto& step : entry.at("candidate_steps").array()) steps.insert(step.integer());
    slots_[bs].assign(steps.begin(), steps.end());
    all.insert(steps.begin(), steps.end());
  }
  candidates_.assign(all.begin(), all.end());
  if (candidates_.empty() || candidates_.front() < 0)
    throw std::invalid_argument("cost adaptive speculation needs non-negative candidate steps");
  if (!(options_.ema_alpha > 0 && options_.ema_alpha <= 1) ||
      !(options_.initial_acceptance > 0 && options_.initial_acceptance < 1) ||
      options_.probe_interval < 1)
    throw std::invalid_argument("invalid cost adaptive speculation options");
  // A neutral prior: p = initial_acceptance with unit weight.
  accepted_ = options_.initial_acceptance;
  rejected_ = 1 - options_.initial_acceptance;
  last_steps_ = initial_steps;
}

const std::vector<std::int64_t>& CostAdaptiveParams::slot(std::int64_t padded) const {
  auto it = slots_.upper_bound(padded);
  if (it != slots_.begin()) --it;
  return it->second;
}

void CostAdaptiveParams::set_cuda_graph_bs(std::optional<std::vector<std::int64_t>> cuda_graph_bs) {
  if (cuda_graph_bs && !cuda_graph_bs->empty()) {
    std::sort(cuda_graph_bs->begin(), cuda_graph_bs->end());
    cuda_graph_bs_ = std::move(cuda_graph_bs);
  } else {
    cuda_graph_bs_.reset();
  }
}

std::int64_t CostAdaptiveParams::bucket(std::int64_t batch_size) const {
  if (!cuda_graph_bs_) return batch_size;
  const auto it = std::lower_bound(cuda_graph_bs_->begin(), cuda_graph_bs_->end(), batch_size);
  return it != cuda_graph_bs_->end() ? *it : batch_size;
}

std::int64_t CostAdaptiveParams::best_steps(std::int64_t batch_size) const {
  const double p = acceptance();
  const std::int64_t padded = bucket(batch_size);
  std::int64_t best = -1;
  double best_rate = 0;
  for (const auto k : slot(padded)) {
    const auto row = costs_.round_ms.find(k);
    if (row == costs_.round_ms.end()) continue;
    // The smallest measured bucket covering the batch (eager beyond it).
    const auto cost = row->second.lower_bound(padded);
    if (cost == row->second.end()) continue;
    double expected = 0, power = 1;
    for (std::int64_t i = 0; i < k; ++i) expected += (power *= p);
    const double rate = (expected + 1) / cost->second;
    if (best < 0 || rate > best_rate) best = k, best_rate = rate;
  }
  return best < 0 ? last_steps_ : best;
}

std::int64_t CostAdaptiveParams::get_steps_for_batch(std::int64_t batch_size) {
  std::int64_t steps = best_steps(batch_size);
  if (steps == 0) {
    // Drafting off yields no acceptance: probe the smallest positive step.
    if (++zero_rounds_ >= options_.probe_interval) {
      const auto& allowed = slot(bucket(batch_size));
      const auto positive = std::upper_bound(allowed.begin(), allowed.end(), 0);
      if (positive != allowed.end()) steps = *positive;
      zero_rounds_ = 0;
    }
  } else {
    zero_rounds_ = 0;
  }
  return last_steps_ = steps;
}

std::optional<std::int64_t> CostAdaptiveParams::on_verify_complete(
    std::span<const std::int64_t> accepted, std::int64_t batch_size) {
  return on_round_complete(accepted, batch_size, last_steps_);
}

std::optional<std::int64_t> CostAdaptiveParams::on_round_complete(
    std::span<const std::int64_t> accepted, std::int64_t, std::int64_t round_steps) {
  // Rows that accepted every one of the round's drafts carry no rejection.
  if (accepted.empty() || round_steps <= 0) return std::nullopt;
  double batch_accepted = 0, batch_rejected = 0;
  for (const auto value : accepted) {
    batch_accepted += static_cast<double>(value);
    if (value < round_steps) batch_rejected += 1;
  }
  const double scale = 1.0 / static_cast<double>(accepted.size());
  accepted_ = (1 - options_.ema_alpha) * accepted_ + options_.ema_alpha * batch_accepted * scale;
  rejected_ = (1 - options_.ema_alpha) * rejected_ + options_.ema_alpha * batch_rejected * scale;
  // Steps are chosen per batch at launch; no immediate switch.
  return std::nullopt;
}

std::optional<std::vector<std::int64_t>> CostAdaptiveParams::cuda_graph_bs_for_step(
    std::int64_t step) const {
  if (!cuda_graph_bs_) return std::nullopt;
  std::vector<std::int64_t> result;
  for (const auto bs : *cuda_graph_bs_) {
    const auto& allowed = slot(bs);
    if (std::find(allowed.begin(), allowed.end(), step) != allowed.end()) result.push_back(bs);
  }
  return result;
}

AdaptiveController::AdaptiveController(AdaptiveSpecWorker& worker,
                                       std::unique_ptr<AdaptiveSpecPolicy> policy)
    : worker_(worker), policy_(std::move(policy)) {
  if (!policy_) throw std::invalid_argument("adaptive controller requires a policy");
}

void AdaptiveController::init_states(std::optional<std::vector<std::int64_t>> cuda_graph_bs) {
  policy_->set_cuda_graph_bs(std::move(cuda_graph_bs));
  for (const auto steps : policy_->candidate_steps()) {
    if (states_.count(steps)) continue;
    worker_.build_adaptive_runtime_state(steps, steps + 1, policy_->cuda_graph_bs_for_step(steps));
    states_.insert(steps);
  }
  // Start on the initial step.
  activate(worker_.speculative_num_steps());
}

void AdaptiveController::activate_step_by_batch(std::int64_t batch_size) {
  const auto target = policy_->get_steps_for_batch(batch_size);
  if (target != worker_.speculative_num_steps()) activate(target);
}

void AdaptiveController::on_verify_complete(std::span<const std::int64_t> accepted,
                                            std::int64_t batch_size, std::int64_t round_steps) {
  if (const auto step = policy_->on_round_complete(accepted, batch_size, round_steps)) activate(*step);
}

void AdaptiveController::activate(std::int64_t steps) {
  if (!states_.count(steps))
    throw std::invalid_argument("Missing adaptive runtime state for steps=" + std::to_string(steps));
  worker_.apply_runtime_state(steps);
}

}  // namespace qvac_grid
