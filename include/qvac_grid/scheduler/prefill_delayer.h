#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <deque>
#include <functional>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace qvac_grid {

// The largest of the latest non-empty prefill attempts (16 by default). A
// successful admission counts its batch size; a rejected attempt counts a
// conservative local estimate. Decode-only and idle scheduler passes do not
// age the high watermark.
class RecentPrefillBatchSizeTracker {
 public:
  explicit RecentPrefillBatchSizeTracker(std::size_t window_size = 16)
      : window_size_(window_size) {
    if (window_size == 0)
      throw std::invalid_argument("window_size must be positive, got 0");
  }

  [[nodiscard]] std::int64_t max_prefill_bs() const {
    return recent_.empty() ? 0 : *std::max_element(recent_.begin(), recent_.end());
  }

  std::int64_t observe_attempt(std::int64_t attempted_prefill_bs) {
    if (attempted_prefill_bs <= 0)
      throw std::invalid_argument(
          "attempted_prefill_bs must be positive for a non-empty attempt, got " +
          std::to_string(attempted_prefill_bs));
    if (recent_.size() == window_size_) recent_.pop_front();
    recent_.push_back(attempted_prefill_bs);
    return max_prefill_bs();
  }

 private:
  std::size_t window_size_;
  std::deque<std::int64_t> recent_;
};

struct PrefillDelayerConfig {
  // --prefill-delayer-max-delay-passes.
  std::int64_t max_delay_passes = 30;
  // --prefill-delayer-token-usage-low-watermark: a prefillable rank whose
  // token usage is below it releases the prefill at once.
  std::optional<double> token_usage_low_watermark;
  // --prefill-delayer-queue-min-ratio: opts in to the queue trigger, which
  // is additive with the slot trigger.
  std::optional<double> queue_min_ratio;
  // --prefill-delayer-max-delay-ms: the wall-clock cap of one queue-trigger
  // delay; 5000 when unset.
  double max_delay_ms = 5000.0;
  // --prefill-delayer-max-wait-ms: the wall-clock cap of a delay the queue
  // trigger did not ask for. A scheduling pass lasts a fraction of a
  // millisecond on an idle engine and a decode step on a busy one, so the
  // pass limit alone holds a request that arrives during decoding far longer
  // than a burst that reaches an idle engine. Unset: the pass limit only.
  std::optional<double> max_wait_ms;
  // --prefill-delayer-lone-wait-ms: the shorter cap while a single rank is
  // prefillable, so a lone request does not wait out max_wait_ms while a
  // burst still gathers. Unset: max_wait_ms for both.
  std::optional<double> lone_wait_ms;
  // Since when no request has been on its way to the scheduler (the time
  // passed in while one is). The lone wait counts from then at the earliest,
  // so the first request of a burst waits for the ones the server is still
  // reading. Unset: the lone wait counts from its start only.
  std::function<std::chrono::steady_clock::time_point(std::chrono::steady_clock::time_point)>
      ingress_quiet_since;
  // --prefill-max-requests.
  std::optional<std::int64_t> prefill_max_requests;
  std::int64_t num_dp_ranks = 1;
  bool attn_dp_enabled = false;
};

// Delays a prefill that only some attention-DP ranks could run, so that the
// ranks prefill together: a prefill launched by one rank makes every other
// rank sit that forward out. Each scheduling pass every rank reports whether
// it could prefill; a mixed answer holds the prefill back for up to
// max_delay_passes passes. With every rank prefillable, the slot trigger (and
// the opt-in queue trigger) may hold it back as well, to let decode reach its
// batch size before a prefill merges.
class PrefillDelayer {
 public:
  using Clock = std::chrono::steady_clock;
  // The fields a rank reports: prefillable, token-watermark force allow,
  // running batch, max prefill batch size, waiting queue length, queue
  // timeout expired, wait timeout expired, lone wait timeout expired. Clocks
  // are local, so the timeouts are decided on the gathered flags.
  using Row = std::array<std::int64_t, 8>;
  // Returns the row of every attention-DP rank (one row without attention
  // DP), this rank's included. Collective: every rank calls it once per
  // scheduling pass, at the same point.
  using Gather = std::function<std::vector<Row>(const Row&)>;

  struct State {
    std::int64_t delayed_count = 0;
    Clock::time_point start_time;
    // The largest prefillable rank count of this delay.
    std::int64_t num_prefillable = 0;
  };

  enum class Estimation { kAll, kNone, kMixed };
  enum class Reason { kNone, kNoWait, kWaitSuccess, kWaitTimeout, kTokenWatermark, kDelay };

  struct Output {
    std::optional<State> next_state;
    Estimation input_estimation = Estimation::kNone;
    bool allow = true;
    Reason reason = Reason::kNone;
    std::int64_t num_prefillable = 0;
    std::int64_t num_token_watermark_force_allow = 0;
    // The accumulated wait of the prefill this pass releases; zero on a
    // delay, whose wait is not finished.
    std::int64_t wait_forward_passes = 0;
    double wait_seconds = 0.0;
  };

  PrefillDelayer(PrefillDelayerConfig config, Gather gather)
      : config_(std::move(config)), gather_(std::move(gather)) {
    if (config_.max_delay_passes <= 0)
      throw std::invalid_argument("prefill delayer needs a positive pass limit");
    if (!gather_) throw std::invalid_argument("prefill delayer needs a gather");
  }

  [[nodiscard]] const PrefillDelayerConfig& config() const noexcept { return config_; }
  [[nodiscard]] const std::optional<State>& state() const noexcept { return state_; }

  Output negotiate_should_allow_prefill(bool local_prefillable, double token_usage,
                                        std::int64_t running_batch = 0,
                                        std::int64_t max_prefill_bs = 0,
                                        std::int64_t max_running_requests = 0,
                                        std::int64_t waiting_queue_len = 0) {
    auto out = negotiate_should_allow_prefill_pure(state_, local_prefillable, token_usage,
        running_batch, max_prefill_bs, max_running_requests, waiting_queue_len, Clock::now());
    state_ = out.next_state;
    return out;
  }

  // Reads and clears only the skip-first flag of this object.
  Output negotiate_should_allow_prefill_pure(const std::optional<State>& prev_state,
                                             bool local_prefillable, double token_usage,
                                             std::int64_t running_batch,
                                             std::int64_t max_prefill_bs,
                                             std::int64_t max_running_requests,
                                             std::int64_t waiting_queue_len,
                                             Clock::time_point now) {
    const bool queue_trigger = config_.queue_min_ratio.has_value();
    const bool local_force_allow = local_prefillable && config_.token_usage_low_watermark &&
                                   token_usage < *config_.token_usage_low_watermark;
    const bool queue_timeout_expired = queue_trigger && prev_state &&
        std::chrono::duration<double, std::milli>(now - prev_state->start_time).count() >=
            config_.max_delay_ms;
    const auto expired = [&](const std::optional<double>& limit, Clock::time_point since) {
      return limit && std::chrono::duration<double, std::milli>(now - since).count() >= *limit;
    };
    const bool wait_timeout_expired = prev_state && expired(config_.max_wait_ms, prev_state->start_time);
    const bool lone_timeout_expired = prev_state && expired(config_.lone_wait_ms,
        config_.ingress_quiet_since
            ? std::max(prev_state->start_time, config_.ingress_quiet_since(now))
            : prev_state->start_time);
    const auto rows = gather_(Row{local_prefillable, local_force_allow, running_batch,
                                  max_prefill_bs, waiting_queue_len, queue_timeout_expired,
                                  wait_timeout_expired, lone_timeout_expired});
    if (rows.empty()) throw std::logic_error("prefill delayer gathered no rank");
    const auto column_max = [&](std::size_t column) {
      std::int64_t value = rows.front()[column];
      for (const auto& row : rows) value = std::max(value, row[column]);
      return value;
    };
    Output out;
    std::int64_t prefillable_min = rows.front()[0];
    for (const auto& row : rows) {
      prefillable_min = std::min(prefillable_min, row[0]);
      out.num_prefillable += row[0];
      out.num_token_watermark_force_allow += row[1];
    }
    out.input_estimation = prefillable_min > 0 ? Estimation::kAll
        : column_max(0) == 0 ? Estimation::kNone : Estimation::kMixed;
    const bool force_allow = column_max(1) > 0;
    const auto release = [&](Reason reason) {
      out.next_state.reset();
      out.allow = true;
      out.reason = reason;
      out.wait_forward_passes = prev_state ? prev_state->delayed_count : 0;
      out.wait_seconds = prev_state
          ? std::chrono::duration<double>(now - prev_state->start_time).count() : 0.0;
      return out;
    };
    // Bounded by the pass limit: on a saturated engine the trigger may never
    // turn false. A wait the queue trigger did not ask for also ends at the
    // wall-clock cap.
    const auto delay_or_time_out = [&](bool queue_wait = false) {
      const auto delayed = prev_state ? prev_state->delayed_count : 0;
      // The lone cap counts the ranks of this pass too: a slow pass can span
      // both the cap and the arrival of the burst's next requests.
      const bool lone = out.num_prefillable <= 1 && (!prev_state || prev_state->num_prefillable <= 1);
      if (delayed >= config_.max_delay_passes - 1 ||
          (!queue_wait && (column_max(6) > 0 || (lone && column_max(7) > 0))))
        return release(Reason::kWaitTimeout);
      out.next_state = prev_state ? *prev_state : State{0, now, 0};
      ++out.next_state->delayed_count;
      out.next_state->num_prefillable =
          std::max(out.next_state->num_prefillable, out.num_prefillable);
      out.allow = false;
      out.reason = Reason::kDelay;
      return out;
    };
    if (out.input_estimation == Estimation::kAll) {
      // Low usage on a rank means an underused engine: no delay.
      if (force_allow) return release(Reason::kTokenWatermark);
      if (!config_.attn_dp_enabled)
        max_running_requests =
            (max_running_requests + config_.num_dp_ranks - 1) / config_.num_dp_ranks;
      const auto running_max = column_max(2);
      const auto prefill_bs_max = column_max(3);
      const auto waiting_max = column_max(4);
      // Queue trigger: hold the prefill until the waiting queue reaches
      // min(running requests * ratio, prefill batch capacity), for decodes
      // that finish one at a time and would cut prefill into tiny batches.
      bool queue_condition = false;
      if (queue_trigger && running_max > 0) {
        const auto capacity = config_.prefill_max_requests.value_or(prefill_bs_max);
        const auto queue_min = std::min(
            static_cast<std::int64_t>(static_cast<double>(running_max) * *config_.queue_min_ratio),
            capacity);
        queue_condition = queue_min > 0 && waiting_max < queue_min && column_max(5) == 0;
      }
      // Slot trigger: with fewer free slots than a prefill batch, the merge
      // would keep decode below its batch size.
      const bool slot_condition = max_running_requests - running_max < prefill_bs_max;
      if (slot_condition || queue_condition) {
        if (!skip_first_delayer_) return delay_or_time_out(queue_condition);
        skip_first_delayer_ = false;
      }
      return release(prev_state ? Reason::kWaitSuccess : Reason::kNoWait);
    }
    // With no prefillable rank the answer does not matter.
    if (out.input_estimation == Estimation::kNone) return release(Reason::kNone);
    if (force_allow) return release(Reason::kTokenWatermark);
    return delay_or_time_out();
  }

 private:
  PrefillDelayerConfig config_;
  Gather gather_;
  std::optional<State> state_;
  bool skip_first_delayer_ = true;
};

// One scheduling pass: negotiates at most once, whichever admission step
// asks first, and every later question of the pass gets that answer.
class PrefillDelayerSinglePass {
 public:
  PrefillDelayerSinglePass(PrefillDelayer& delayer, double token_usage)
      : delayer_(delayer), token_usage_(token_usage) {}

  bool negotiate_should_allow_prefill(bool local_prefillable, std::int64_t running_batch = 0,
                                      std::int64_t max_prefill_bs = 0,
                                      std::int64_t max_running_requests = 0,
                                      std::int64_t waiting_queue_len = 0) {
    if (local_prefillable) {
      // The negotiation precedes the batch, so a rejected pass has no exact
      // batch size: the waiting requests, bounded by the local free slots.
      auto local_max_running = max_running_requests;
      const auto& config = delayer_.config();
      if (!config.attn_dp_enabled)
        local_max_running = (max_running_requests + config.num_dp_ranks - 1) / config.num_dp_ranks;
      const auto free_slots = std::max<std::int64_t>(local_max_running - running_batch, 1);
      attempted_prefill_bs_ = std::max(attempted_prefill_bs_,
          std::min(std::max<std::int64_t>(waiting_queue_len, 1), free_slots));
    }
    if (!result_)
      result_ = delayer_.negotiate_should_allow_prefill(local_prefillable, token_usage_,
          running_batch, max_prefill_bs, max_running_requests, waiting_queue_len);
    return result_->allow;
  }

  // Ends the pass; a pass that never asked reports a rank that cannot
  // prefill. Returns the batch size the tracker observes: the admitted one,
  // else the attempted estimate (zero for a pass without an attempt).
  std::int64_t finalize(std::int64_t actual_prefill_bs) {
    if (!result_) (void)negotiate_should_allow_prefill(false);
    return actual_prefill_bs ? actual_prefill_bs : attempted_prefill_bs_;
  }

  [[nodiscard]] const std::optional<PrefillDelayer::Output>& result() const noexcept {
    return result_;
  }

 private:
  PrefillDelayer& delayer_;
  double token_usage_;
  std::optional<PrefillDelayer::Output> result_;
  std::int64_t attempted_prefill_bs_ = 0;
};

}  // namespace qvac_grid
