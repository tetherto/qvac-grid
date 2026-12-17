#pragma once

// Scheduler projection of the shared ServerArgs. Rank transport is owned by
// server_args_wire.cpp; this view contains no separate CLI parser.

#include <cstdint>
#include <cstddef>
#include <optional>
#include <string>

namespace qvac_grid {

struct ScheduleArguments {
  std::string schedule_policy = "fcfs";
  // Declared but unused by the scheduler.
  std::int64_t num_continuous_decode_steps = 1;
  std::string retraction_policy = "length";
  std::optional<std::int64_t> prefill_max_requests;
  std::optional<std::int64_t> default_priority_value;
  bool disable_overlap_schedule = false;
  bool enable_metrics = false;
  // --max-prefill-tokens: the prefill budget per batch.
  std::int64_t max_prefill_tokens = 16384;
  std::optional<std::size_t> max_queued_requests;
  // --enable-priority-scheduling, --disable-priority-preemption,
  // --schedule-low-priority-values-first and
  // --priority-scheduling-preemption-threshold.
  bool enable_priority_scheduling = false;
  bool disable_priority_preemption = false;
  bool schedule_low_priority_values_first = false;
  std::int64_t priority_scheduling_preemption_threshold = 10;
  // --enable-mixed-chunk: a decode batch may carry a prefill chunk (with
  // chunked prefill on).
  bool enable_mixed_chunk = false;
  // --enable-exact-chunk-fill: raw-token prefill budget charges.
  bool exact_chunk_fill = false;
  // --disable-overlap-after-prefill: a prefill's result is returned before the
  // next batch is scheduled.
  bool disable_overlap_after_prefill = false;
  // Decode scheduling rounds between prefill batches; 0 (the default) disables
  // deferral and positive values opt in to it.
  std::int64_t prefill_decode_interval = 0;
  // --enable-prefill-delayer and its --prefill-delayer-* limits.
  bool enable_prefill_delayer = false;
  std::int64_t prefill_delayer_max_delay_passes = 30;
  std::optional<double> prefill_delayer_token_usage_low_watermark;
  std::optional<double> prefill_delayer_queue_min_ratio;
  std::optional<double> prefill_delayer_max_delay_ms;
  std::optional<double> prefill_delayer_max_wait_ms;
  std::optional<double> prefill_delayer_lone_wait_ms;
  // --schedule-conservativeness: scales the new-token ratio admission
  // reserves for running requests.
  double schedule_conservativeness = 1.0;
  // The raw graph switches; read them through decode/
  // prefill_cuda_graph_disabled. A disabled decode phase runs eagerly.
  bool disable_cuda_graph = false;
  bool disable_decode_cuda_graph = false;   // --disable-decode-cuda-graph
  bool disable_prefill_cuda_graph = false;  // --disable-prefill-cuda-graph
  // --mem-fraction-static; 0 when not given.
  double mem_fraction_static = 0.0;
  // The effective --reasoning-parser (the model's default when the flag is
  // unset); empty for none. The scheduler encodes its think_end_token for
  // the reasoning grammar wrapper.
  std::string grammar_backend;
  std::string reasoning_parser;
  // --watchdog-timeout: seconds a forward batch may run before the
  // scheduler watchdog takes the server down; 0 disables it.
  double watchdog_timeout = 300.0;
};

}  // namespace qvac_grid
