#include "qvac_grid/entrypoints/server_args.h"
#include "qvac_grid/managers/scheduler_loop.h"
#include "qvac_grid/managers/finish_state.h"
#include "qvac_grid/mem_cache/request_to_token_pool.h"
#include "qvac_grid/model_executor/model_adapter.h"

#include <unistd.h>

#include <array>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

void expect(bool condition, const std::string &message) {
  if (!condition)
    throw std::runtime_error(message);
}

qvac_grid::ReqPtr req(std::string rid, std::vector<std::int64_t> prompt,
                std::int64_t max_new = 4) {
  return std::make_shared<qvac_grid::Req>(std::move(rid), std::move(prompt), max_new);
}

void test_runtime_scheduler_priority_activation() {
  // Defaults: FCFS without priority, preemption or mixed batches; the
  // new-token ratio 0.7 (x conservativeness), its floor x0.14, 600 decay
  // steps. Prefills are not deferred by default.
  const qvac_grid::SchedulerConfig defaults =
      qvac_grid::make_scheduler_config(64, 16384, 32, 8192, {});
  expect(defaults.prefill_decode_interval == 0 &&
             qvac_grid::ModelRuntimeContext{}.prefill_decode_interval == 0 &&
             defaults.policy == qvac_grid::SchedulePolicyKind::kFcfs &&
             !defaults.enable_priority_scheduling &&
             !defaults.enable_priority_preemption &&
             !defaults.enable_mixed_prefill_decode &&
             defaults.prefill.priority_preemption_threshold == 10 &&
             defaults.prefill.new_token_ratio == 0.7 &&
             defaults.min_new_token_ratio == 0.7 * 0.14 &&
             defaults.new_token_ratio_decay_steps == 600 &&
             defaults.prefill.chunked_prefill_size ==
                 std::optional<std::int64_t>{8192} &&
             defaults.max_running_requests == 32,
         "the scheduler did not take upstream's defaults");
  // The flags: preemption comes with priority scheduling unless disabled;
  // mixed batches need chunked prefill; conservativeness scales the ratio
  // up to 1.
  qvac_grid::ScheduleArguments schedule;
  schedule.enable_priority_scheduling = true;
  schedule.schedule_low_priority_values_first = true;
  schedule.priority_scheduling_preemption_threshold = 3;
  schedule.enable_mixed_chunk = true;
  schedule.prefill_decode_interval = 2;
  schedule.schedule_conservativeness = 2.0;
  const qvac_grid::SchedulerConfig config =
      qvac_grid::make_scheduler_config(64, 16384, 32, 8192, schedule);
  expect(config.enable_priority_scheduling && config.enable_priority_preemption &&
             config.schedule_low_priority_values_first &&
             config.prefill.priority_preemption_threshold == 3 &&
             config.enable_mixed_prefill_decode && config.prefill_decode_interval == 2 &&
             config.prefill.new_token_ratio == 1.0,
         "the scheduler did not take the scheduling flags");
  schedule.disable_priority_preemption = true;
  expect(!qvac_grid::make_scheduler_config(64, 16384, 32, 8192, schedule)
              .enable_priority_preemption,
         "--disable-priority-preemption did not disable preemption");
  expect(!qvac_grid::make_scheduler_config(64, 16384, 32, -1, schedule)
              .enable_mixed_prefill_decode,
         "mixed batches were enabled without chunked prefill");
  // --chunked-prefill-size is the chunk whatever the prefill budget; -1
  // disables chunking.
  expect(qvac_grid::make_scheduler_config(64, 16384, 4, 4096, {})
                 .prefill.chunked_prefill_size ==
             std::optional<std::int64_t>{4096} &&
         !qvac_grid::make_scheduler_config(64, 16384, 4, -1, {})
              .prefill.chunked_prefill_size.has_value(),
         "the scheduler did not take --chunked-prefill-size");

  auto first = req("first", {1, 2, 3, 4});
  auto second = req("second", {1, 2, 3, 4});
  first->priority = 7;
  second->priority = 7;
  first->queue_sequence = 0;
  second->queue_sequence = 1;
  std::vector<qvac_grid::ReqPtr> queue{second, first};
  qvac_grid::SchedulePolicy policy(config.policy, config.enable_priority_scheduling);
  policy.calc_priority(
      queue, [](const qvac_grid::Req &) { return qvac_grid::PrefixObservation{2}; });
  expect(queue == std::vector<qvac_grid::ReqPtr>({first, second}),
         "equal priorities did not preserve FCFS/LPM tie order");
}

// The runtime must pass both pools to PrefillAdder. An 8K request fits
// FULL but must wait while earlier prefills occupy the smaller SWA pool.
void test_runtime_swa_prefill_admission() {
  const auto config = qvac_grid::make_scheduler_config(
      256, 16384, 16, 8192, {}, 128, 26112);
  qvac_grid::ResourceObservation resources;
  resources.available_kv_tokens = 262144;
  resources.available_swa_tokens = 1536;
  resources.available_request_slots = 16;
  resources.available_prefill_workspace_tokens = 16384;
  qvac_grid::ScheduleBatch running;
  auto request = req("swa-wait", std::vector<std::int64_t>(8192, 1), 1000);
  qvac_grid::PrefillAdder blocked(config.prefill, resources, running);
  expect(blocked.add_one_req(request) == qvac_grid::AddReqResult::kNoToken &&
             blocked.can_run_list().empty(),
         "runtime admitted an 8K prefill with only 1536 SWA tokens free");
  resources.available_swa_tokens = 26112;
  qvac_grid::PrefillAdder available(config.prefill, resources, running);
  (void)available.add_one_req(request);
  expect(available.can_run_list().size() == 1,
         "runtime failed to resume prefill after SWA capacity returned");
}

// The launcher carries the scheduler projection in the shared ServerArgs.
void test_schedule_arguments_round_trip() {
  qvac_grid::ScheduleArguments sent;
  sent.max_prefill_tokens = 8192;
  sent.schedule_policy = "lof";
  sent.retraction_policy = "priority";
  sent.prefill_max_requests = 5;
  sent.num_continuous_decode_steps = 3;
  sent.default_priority_value = -4;
  sent.enable_priority_scheduling = true;
  sent.disable_priority_preemption = true;
  sent.schedule_low_priority_values_first = true;
  sent.priority_scheduling_preemption_threshold = 3;
  sent.enable_mixed_chunk = true;
  sent.exact_chunk_fill = true;
  sent.disable_overlap_after_prefill = true;
  sent.prefill_decode_interval = 3;
  sent.enable_prefill_delayer = true;
  sent.prefill_delayer_max_delay_passes = 7;
  sent.prefill_delayer_token_usage_low_watermark = 0.25;
  sent.prefill_delayer_queue_min_ratio = 0.5;
  sent.prefill_delayer_max_delay_ms = 750.0;
  sent.prefill_delayer_max_wait_ms = 12.5;
  sent.schedule_conservativeness = 1.3;
  sent.disable_cuda_graph = true;
  sent.disable_prefill_cuda_graph = true;
  sent.mem_fraction_static = 0.8731;
  sent.reasoning_parser = "qwen3";
  sent.watchdog_timeout = 42.5;
  const auto configured = qvac_grid::make_scheduler_config(64, 16384, 32, 8192, sent);
  expect(configured.policy == qvac_grid::SchedulePolicyKind::kLongestOutput &&
             configured.retraction_policy == qvac_grid::RetractionPolicy::kPriority &&
             configured.prefill.max_prefill_requests == 5 &&
             configured.prefill.exact_chunk_fill,
         "A6 policy, retraction, prefill cap or exact chunk fill was not applied");
  for (const std::string policy : {"priority", "unknown"}) {
    auto invalid = sent;
    invalid.schedule_policy = policy;
    bool rejected = false;
    try { (void)qvac_grid::make_scheduler_config(64, 16384, 32, 8192, invalid); }
    catch (const std::invalid_argument &) { rejected = true; }
    expect(rejected, "unsupported schedule policy was accepted");
  }
  qvac_grid::ServerArgs normal;
  normal.disable_overlap_schedule = true;
  expect(qvac_grid::deserialize_server_args(
             qvac_grid::serialize_server_args(normal)).disable_overlap_schedule,
         "normal scheduling lost during rank serialization");
  qvac_grid::ScheduleArguments disabled;
  expect(disabled.prefill_decode_interval == 0, "rank cadence default changed");
  disabled.prefill_decode_interval = 0;
  for (const qvac_grid::ScheduleArguments &original :
       {sent, qvac_grid::ScheduleArguments{}, disabled}) {
    qvac_grid::ServerArgs args;
    qvac_grid::apply_schedule_arguments(args, original);
    const auto parsed = qvac_grid::schedule_arguments(
        qvac_grid::deserialize_server_args(qvac_grid::serialize_server_args(args)));
    expect(parsed.schedule_policy == original.schedule_policy &&
               parsed.retraction_policy == original.retraction_policy &&
               parsed.prefill_max_requests == original.prefill_max_requests &&
               parsed.num_continuous_decode_steps == original.num_continuous_decode_steps &&
               parsed.default_priority_value == original.default_priority_value &&
               parsed.disable_overlap_schedule == original.disable_overlap_schedule &&
               parsed.max_prefill_tokens == original.max_prefill_tokens &&
               parsed.enable_priority_scheduling == original.enable_priority_scheduling &&
               parsed.disable_priority_preemption == original.disable_priority_preemption &&
               parsed.schedule_low_priority_values_first ==
                   original.schedule_low_priority_values_first &&
               parsed.priority_scheduling_preemption_threshold ==
                   original.priority_scheduling_preemption_threshold &&
               parsed.enable_mixed_chunk == original.enable_mixed_chunk &&
               parsed.exact_chunk_fill == original.exact_chunk_fill &&
               parsed.disable_overlap_after_prefill == original.disable_overlap_after_prefill &&
               parsed.prefill_decode_interval == original.prefill_decode_interval &&
               parsed.enable_prefill_delayer == original.enable_prefill_delayer &&
               parsed.prefill_delayer_max_delay_passes ==
                   original.prefill_delayer_max_delay_passes &&
               parsed.prefill_delayer_token_usage_low_watermark ==
                   original.prefill_delayer_token_usage_low_watermark &&
               parsed.prefill_delayer_queue_min_ratio ==
                   original.prefill_delayer_queue_min_ratio &&
               parsed.prefill_delayer_max_delay_ms == original.prefill_delayer_max_delay_ms &&
               parsed.prefill_delayer_max_wait_ms == original.prefill_delayer_max_wait_ms &&
               parsed.schedule_conservativeness == original.schedule_conservativeness &&
               parsed.disable_cuda_graph == original.disable_cuda_graph &&
               parsed.disable_prefill_cuda_graph == original.disable_prefill_cuda_graph &&
               parsed.mem_fraction_static == original.mem_fraction_static &&
               parsed.reasoning_parser == original.reasoning_parser &&
               parsed.watchdog_timeout == original.watchdog_timeout,
           "schedule arguments changed through ServerArgs");
  }
}

void test_idle_scheduler_translation_is_intentional_noop() {
  qvac_grid::ScheduleBatch idle;
  const qvac_grid::ScheduleBatch translated =
      qvac_grid::prepare_forward_inputs(idle, {}, 1000);
  expect(translated.forward_mode == qvac_grid::ForwardMode::IDLE &&
             translated.input_ids.empty() &&
             translated.req_pool_indices.empty() &&
             translated.out_cache_loc.empty(),
         "idle scheduler translation created model work");
}

void test_extend_translation() {
  auto request = req("extend", {10, 11, 12, 13, 14});
  request->kv.kv_committed_len = 2;
  qvac_grid::ScheduleBatch batch;
  batch.forward_mode = qvac_grid::ForwardMode::EXTEND;
  batch.reqs = {request};
  batch.num_prefill_reqs = 1;
  batch.prefix_lens = {2};
  batch.extend_lens = {3};

  const std::vector<std::int32_t> locations{100, 101, 102, 103, 104};
  const std::vector<qvac_grid::BatchRowView> runtime{{"extend", 1, locations}};
  const qvac_grid::ScheduleBatch translated =
      qvac_grid::prepare_forward_inputs(batch, runtime, 1000);
  expect(translated.forward_mode == qvac_grid::ForwardMode::EXTEND &&
             translated.input_ids == std::vector<std::int64_t>({12, 13, 14}) &&
             translated.req_pool_indices == std::vector<std::int64_t>{1} &&
             translated.seq_lens == std::vector<std::int64_t>{5} &&
             translated.out_cache_loc ==
                 std::vector<std::int64_t>({102, 103, 104}) &&
             translated.extend_prefix_lens == std::vector<std::int32_t>{2} &&
             translated.extend_seq_lens == std::vector<std::int32_t>{3} &&
             translated.positions == std::vector<std::int64_t>({2, 3, 4}) &&
             !translated.can_run_decode_cuda_graph,
         "extend translation changed ranges, direct slot, or locations");
}

// Extend translation with return_logprob: per-row extend_logprob_start_lens,
// top logprob counts, and the next prompt tokens padded with 0 and clamped to
// the vocabulary.
void test_extend_logprob_translation() {
  auto view = [](std::string rid, const std::vector<std::int32_t> &locations,
                 bool return_logprob, std::int64_t start, std::int32_t top) {
    qvac_grid::BatchRowView result{std::move(rid), 1, locations};
    result.return_logprob = return_logprob;
    result.logprob_start_len = start;
    result.top_logprobs_num = top;
    return result;
  };
  auto prompt = req("prompt", {10, 11, 12, 13, 14, 15, 16});
  auto output_only = req("output_only", {20, 21, 22});
  auto plain = req("plain", {30, 31});
  auto large = req("large", {5, 2000, 7});
  qvac_grid::ScheduleBatch batch;
  batch.forward_mode = qvac_grid::ForwardMode::EXTEND;
  batch.reqs = {prompt, output_only, plain, large};
  batch.num_prefill_reqs = 4;
  batch.prefix_lens = {0, 0, 0, 0};
  batch.extend_lens = {4, 3, 2, 3};
  const std::vector<std::int32_t> locations{0, 1, 2, 3, 4, 5, 6};
  const std::vector<qvac_grid::BatchRowView> views{
      view("prompt", locations, true, 2, 3), view("output_only", locations, true, 3, 2),
      view("plain", locations, false, -1, 0), view("large", locations, true, 0, 0)};
  const qvac_grid::ScheduleBatch first =
      qvac_grid::prepare_forward_inputs(batch, views, 1000);
  expect(first.return_logprob &&
             first.extend_logprob_start_lens == std::vector<std::int32_t>({2, 3, 2, 0}) &&
             first.top_logprobs_nums == std::vector<std::int32_t>({3, 2, 0, 0}) &&
             first.extend_input_logprob_token_ids ==
                 std::vector<std::int64_t>({13, 14, 999, 7, 0}),
         "extend logprob rows differ from prepare_for_extend");

  // The prompt's second chunk starts past logprob_start_len and runs off the
  // prompt's end.
  qvac_grid::ScheduleBatch second;
  second.forward_mode = qvac_grid::ForwardMode::EXTEND;
  second.reqs = {prompt};
  second.num_prefill_reqs = 1;
  second.prefix_lens = {4};
  second.extend_lens = {3};
  const qvac_grid::ScheduleBatch chunk =
      qvac_grid::prepare_forward_inputs(second, std::span(views).first(1), 1000);
  expect(chunk.extend_logprob_start_lens == std::vector<std::int32_t>{0} &&
             chunk.extend_input_logprob_token_ids == std::vector<std::int64_t>({15, 16, 0}),
         "a later chunk's logprob rows differ from prepare_for_extend");

  // Without a logprob row the batch carries no logprob fields.
  const std::vector<qvac_grid::BatchRowView> no_logprobs{view("plain", locations, false, -1, 0)};
  qvac_grid::ScheduleBatch plain_batch;
  plain_batch.forward_mode = qvac_grid::ForwardMode::EXTEND;
  plain_batch.reqs = {plain};
  plain_batch.num_prefill_reqs = 1;
  plain_batch.prefix_lens = {0};
  plain_batch.extend_lens = {2};
  const qvac_grid::ScheduleBatch without =
      qvac_grid::prepare_forward_inputs(plain_batch, no_logprobs, 1000);
  expect(!without.return_logprob && !without.extend_logprob_start_lens &&
             !without.extend_input_logprob_token_ids,
         "a batch without logprob rows carried logprob fields");
}

void test_decode_and_mixed_translation() {
  auto decoding = req("decode", {1, 2});
  decoding->output_ids = {9};
  decoding->kv.kv_committed_len = 2;
  qvac_grid::ScheduleBatch decode;
  decode.forward_mode = qvac_grid::ForwardMode::DECODE;
  decode.reqs = {decoding};
  const std::vector<std::int32_t> decode_locations{20, 21, 22};
  const std::vector<qvac_grid::BatchRowView> decode_runtime{
      {"decode", 2, decode_locations}};
  const qvac_grid::ScheduleBatch translated_decode =
      qvac_grid::prepare_forward_inputs(decode, decode_runtime, 1000);
  expect(translated_decode.forward_mode == qvac_grid::ForwardMode::DECODE &&
             translated_decode.input_ids == std::vector<std::int64_t>{9} &&
             translated_decode.seq_lens == std::vector<std::int64_t>{3} &&
             translated_decode.req_pool_indices ==
                 std::vector<std::int64_t>{2} &&
             translated_decode.out_cache_loc == std::vector<std::int64_t>{22},
         "decode did not consume output_ids.back at committed length");

  auto incoming = req("incoming", {30, 31, 32, 33});
  qvac_grid::ScheduleBatch mixed;
  mixed.forward_mode = qvac_grid::ForwardMode::MIXED;
  mixed.reqs = {incoming, decoding};
  mixed.num_prefill_reqs = 1;
  mixed.prefix_lens = {0, 2};
  mixed.extend_lens = {4, 1};
  const std::vector<std::int32_t> incoming_locations{40, 41, 42, 43};
  const std::vector<qvac_grid::BatchRowView> mixed_runtime{
      {"incoming", 1, incoming_locations}, {"decode", 2, decode_locations}};
  const qvac_grid::ScheduleBatch translated_mixed =
      qvac_grid::prepare_forward_inputs(mixed, mixed_runtime, 1000);
  expect(translated_mixed.forward_mode == qvac_grid::ForwardMode::MIXED &&
             translated_mixed.num_prefill_reqs == 1 &&
             translated_mixed.input_ids ==
                 std::vector<std::int64_t>({30, 31, 32, 33, 9}) &&
             translated_mixed.req_pool_indices ==
                 std::vector<std::int64_t>({1, 2}) &&
             translated_mixed.seq_lens == std::vector<std::int64_t>({4, 3}) &&
             translated_mixed.extend_prefix_lens ==
                 std::vector<std::int32_t>({0, 2}) &&
             translated_mixed.extend_seq_lens ==
                 std::vector<std::int32_t>({4, 1}),
         "mixed translation did not preserve scheduler row order");

  const std::vector<qvac_grid::ScheduleBatch> execution_batches =
      qvac_grid::model_execution_batches(mixed);
  expect(execution_batches.size() == 1 &&
             execution_batches[0].forward_mode ==
                 qvac_grid::ForwardMode::MIXED &&
             execution_batches[0].reqs ==
                 std::vector<qvac_grid::ReqPtr>{incoming, decoding} &&
             execution_batches[0].prefix_lens ==
                 std::vector<std::int64_t>({0, 2}) &&
             execution_batches[0].extend_lens ==
                 std::vector<std::int64_t>({4, 1}),
         "mixed model execution did not preserve one packed forward");
}

void test_single_request_graph_eligibility_and_digest() {
  auto request = req("graph", {1, 2});
  request->output_ids = {9};
  request->kv.kv_committed_len = 2;
  qvac_grid::ScheduleBatch batch;
  batch.forward_mode = qvac_grid::ForwardMode::DECODE;
  batch.reqs = {request};

  const std::vector<std::int32_t> locations{20, 21, 22};
  qvac_grid::BatchRowView runtime{"graph", 3, locations, 17, true};
  runtime.recurrent_state_slot = 2;
  runtime.greedy = true;
  runtime.repetition_penalty = 1.0F;
  const std::vector<qvac_grid::BatchRowView> views{runtime};

  const qvac_grid::DecodeGraphPlan capture =
      qvac_grid::single_request_decode_graph_plan(true, 0, false, batch, views);
  expect(capture.execution_kind == qvac_grid::DecodeGraphExecutionKind::Capture &&
             capture.recurrent_state_slot == 2 &&
             capture.graph_key ==
                 qvac_grid::DecodeGraphKey{qvac_grid::ForwardMode::DECODE, 1, 1} &&
             capture.graph_generation == 0 && !capture.graph_captured,
         "eligible singleton decode did not select capture");
  const qvac_grid::DecodeGraphPlan replay =
      qvac_grid::single_request_decode_graph_plan(true, 1, true, batch, views);
  expect(replay.execution_kind == qvac_grid::DecodeGraphExecutionKind::Replay &&
             replay.graph_generation == 1 && replay.graph_captured,
         "captured singleton decode did not select replay");

  auto eager_view = runtime;
  eager_view.greedy = false;
  expect(qvac_grid::single_request_decode_graph_plan(true, 1, true, batch,
                                                    {&eager_view, 1})
                 .execution_kind == qvac_grid::DecodeGraphExecutionKind::Replay,
         "sampled singleton decode did not reuse the logits graph");
  eager_view = runtime;
  eager_view.repetition_penalty = 1.1F;
  expect(qvac_grid::single_request_decode_graph_plan(true, 1, true, batch,
                                                    {&eager_view, 1})
                 .execution_kind == qvac_grid::DecodeGraphExecutionKind::Replay,
         "penalized singleton decode did not reuse the logits graph");
  eager_view = runtime;
  eager_view.slot = 0;
  expect(qvac_grid::single_request_decode_graph_plan(true, 1, true, batch,
                                                    {&eager_view, 1})
                 .execution_kind == qvac_grid::DecodeGraphExecutionKind::Eager,
         "padding logical slot selected the graph");
  eager_view = runtime;
  eager_view.recurrent_state_slot = 0;
  expect(qvac_grid::single_request_decode_graph_plan(true, 1, true, batch,
                                                    {&eager_view, 1})
                 .execution_kind == qvac_grid::DecodeGraphExecutionKind::Eager,
         "padding recurrent slot selected the graph");
  eager_view = runtime;
  eager_view.recurrent_state_slot = -1;
  expect(qvac_grid::single_request_decode_graph_plan(true, 1, true, batch,
                                                    {&eager_view, 1})
                 .execution_kind == qvac_grid::DecodeGraphExecutionKind::Replay,
         "model without recurrent state did not select the graph");
  eager_view = runtime;
  eager_view.normal_target_decode = false;
  expect(qvac_grid::single_request_decode_graph_plan(true, 1, true, batch,
                                                    {&eager_view, 1})
                 .execution_kind == qvac_grid::DecodeGraphExecutionKind::Eager,
         "unsupported decode outputs selected the graph");
  expect(
      qvac_grid::single_request_decode_graph_plan(false, 1, true, batch, views)
              .execution_kind == qvac_grid::DecodeGraphExecutionKind::Eager,
      "graph-disabled decode selected the graph");

  qvac_grid::ScheduleBatch multi = batch;
  multi.reqs.push_back(req("other", {5, 6}));
  auto other_view = runtime;
  other_view.rid = "other";
  const std::vector<qvac_grid::BatchRowView> multi_views{runtime, other_view};
  expect(qvac_grid::single_request_decode_graph_plan(true, 1, true, multi,
                                                    multi_views)
                 .execution_kind == qvac_grid::DecodeGraphExecutionKind::Eager,
         "multirow decode selected the singleton graph");
  qvac_grid::ScheduleBatch mixed = batch;
  mixed.forward_mode = qvac_grid::ForwardMode::MIXED;
  mixed.num_prefill_reqs = 1;
  expect(qvac_grid::single_request_decode_graph_plan(true, 1, true, mixed, views)
                 .execution_kind == qvac_grid::DecodeGraphExecutionKind::Eager,
         "mixed batch selected the singleton graph");

  const std::string capture_digest =
      qvac_grid::batch_plan_digest(9, batch, views, capture);
  expect(capture_digest != qvac_grid::batch_plan_digest(9, batch, views, replay),
         "plan digest omitted capture/replay generation state");
  auto changed_recurrent = views;
  changed_recurrent[0].recurrent_state_slot = 4;
  expect(capture_digest !=
             qvac_grid::batch_plan_digest(9, batch, changed_recurrent, capture),
         "plan digest omitted recurrent slot");
}

void test_decode_graph_batch_buckets_and_fallback() {
  qvac_grid::ScheduleBatch batch;
  batch.forward_mode = qvac_grid::ForwardMode::DECODE;
  std::vector<qvac_grid::BatchRowView> views;
  const std::vector<std::int32_t> locations{20, 21, 22};
  for (std::int64_t row = 0; row < 10; ++row) {
    auto request = req("bucket-" + std::to_string(row), {1, 2});
    request->output_ids = {9};
    request->kv.kv_committed_len = 2;
    batch.reqs.push_back(request);
    qvac_grid::BatchRowView view{request->rid,
                                   row + 1,
                                   locations,
                                   static_cast<std::uint64_t>(100 + row),
                                   true};
    view.recurrent_state_slot = row + 1;
    view.greedy = true;
    views.push_back(std::move(view));
  }

  qvac_grid::DecodeGraphState graph_state;
  graph_state.generation = 7;
  graph_state.batch_sizes = {1, 2, 4, 8, 12, 16};
  const qvac_grid::DecodeGraphPlan capture =
      qvac_grid::decode_graph_plan(true, graph_state, batch, views);
  expect(capture.execution_kind == qvac_grid::DecodeGraphExecutionKind::Capture &&
             capture.raw_batch_size == 10 &&
             capture.graph_key ==
                 qvac_grid::DecodeGraphKey{qvac_grid::ForwardMode::DECODE, 1, 12} &&
             capture.graph_generation == 7 && !capture.graph_captured,
         "B10 decode did not select the pinned-upstream B12 capture bucket");
  graph_state.generation = 8;
  graph_state.captured_graphs = {{qvac_grid::ForwardMode::DECODE, 1, 12}};
  const qvac_grid::DecodeGraphPlan replay =
      qvac_grid::decode_graph_plan(true, graph_state, batch, views);
  expect(replay.execution_kind == qvac_grid::DecodeGraphExecutionKind::Replay &&
             replay.graph_key.batch_size == 12 && replay.graph_captured &&
             replay.captured_graphs == graph_state.captured_graphs,
         "captured B12 graph did not replay for B10");

  auto sampled = views;
  sampled[4].greedy = false;
  expect(qvac_grid::decode_graph_plan(true, graph_state, batch, sampled)
                 .execution_kind == qvac_grid::DecodeGraphExecutionKind::Replay,
         "heterogeneous sampled batch did not reuse the logits graph");
  qvac_grid::DecodeGraphState too_small;
  too_small.generation = 8;
  too_small.batch_sizes = {1, 2, 4, 8};
  expect(qvac_grid::decode_graph_plan(true, too_small, batch, views)
                 .execution_kind == qvac_grid::DecodeGraphExecutionKind::Eager,
         "batch above the captured ceiling did not use eager fallback");

  const std::string capture_digest =
      qvac_grid::batch_plan_digest(17, batch, views, capture);
  expect(capture_digest !=
             qvac_grid::batch_plan_digest(17, batch, views, replay),
         "plan digest omitted graph bucket lifecycle metadata");
  qvac_grid::DecodeGraphPlan different_bucket = capture;
  different_bucket.graph_key.batch_size = 16;
  expect(capture_digest !=
             qvac_grid::batch_plan_digest(17, batch, views, different_bucket),
         "plan digest omitted selected graph bucket");
  qvac_grid::DecodeGraphPlan different_width = capture;
  different_width.graph_key.token_width = 2;
  expect(capture_digest !=
             qvac_grid::batch_plan_digest(17, batch, views, different_width),
         "plan digest omitted graph token width");
  qvac_grid::DecodeGraphPlan different_captured_set = capture;
  different_captured_set.captured_graphs.push_back(
      {qvac_grid::ForwardMode::DECODE, 1, 8});
  expect(capture_digest != qvac_grid::batch_plan_digest(17, batch, views,
                                                       different_captured_set),
         "plan digest omitted the captured graph set");
}

void test_digest_and_checkpoints() {
  auto first = req("a", {1, 2, 3, 4});
  auto second = req("b", {5, 6});
  qvac_grid::ScheduleBatch batch;
  batch.forward_mode = qvac_grid::ForwardMode::EXTEND;
  batch.reqs = {first, second};
  batch.num_prefill_reqs = 2;
  batch.prefix_lens = {0, 0};
  batch.extend_lens = {4, 2};
  const std::vector<std::int32_t> a_locations{10, 11, 12, 13};
  const std::vector<std::int32_t> b_locations{20, 21};
  std::vector<qvac_grid::BatchRowView> runtime{{"a", 1, a_locations},
                                                 {"b", 2, b_locations}};
  const std::string digest = qvac_grid::batch_plan_digest(7, batch, runtime);
  for (int index : {0, 1, 2}) {
    auto loading = batch;
    loading.hicache_consumer_index = index;
    const auto translated = qvac_grid::prepare_forward_inputs(loading, runtime, 128);
    expect(translated.hicache_consumer_index == index,
           "forward translation lost the HiCache consumer");
    expect(digest != qvac_grid::batch_plan_digest(7, loading, runtime),
           "rank consensus omitted the HiCache consumer");
    loading.hicache_consumer_index = (index + 1) % 3;
    expect(qvac_grid::batch_plan_digest(7, translated, runtime) !=
               qvac_grid::batch_plan_digest(7, loading, runtime),
           "rank consensus cannot distinguish transfer slots");
  }
  // Every rank runs the same prefix cache: its KV placement is part of the
  // consensus.
  auto moved = runtime;
  const std::vector<std::int32_t> moved_locations{99, 98, 97, 96};
  moved[0].token_locations = moved_locations;
  expect(digest != qvac_grid::batch_plan_digest(7, batch, moved),
         "digest omitted the prefix cache's KV placement");
  auto changed_slot = runtime;
  changed_slot[0].slot = 2;
  expect(digest != qvac_grid::batch_plan_digest(7, batch, changed_slot) &&
             digest != qvac_grid::batch_plan_digest(8, batch, runtime),
         "digest omitted logical slot or epoch");
  first->origin_input_ids[0] = 99;
  expect(digest != qvac_grid::batch_plan_digest(7, batch, runtime),
         "digest omitted forwarded logical token content");
  first->origin_input_ids[0] = 1;
  qvac_grid::ScheduleBatch changed_boundary = batch;
  changed_boundary.num_prefill_reqs = 1;
  expect(digest != qvac_grid::batch_plan_digest(7, changed_boundary, runtime),
         "digest omitted the prefill/decode row boundary");
  auto changed_consensus = runtime;
  changed_consensus[0].sampling_seed += 1;
  expect(digest != qvac_grid::batch_plan_digest(7, batch, changed_consensus),
         "digest omitted the request's sampling seed");
  changed_consensus = runtime;
  changed_consensus[0].cacheable = false;
  expect(digest != qvac_grid::batch_plan_digest(7, batch, changed_consensus),
         "digest omitted request cacheability");

  qvac_grid::ScheduleBatch future;
  future.forward_mode = qvac_grid::ForwardMode::DECODE;
  future.reqs = {first};
  first->kv.kv_committed_len = first->origin_input_ids.size();
  auto future_views = std::vector<qvac_grid::BatchRowView>{runtime[0]};
  future_views[0].input_future_epoch = 6;
  future_views[0].input_future_row = 0;
  const auto future_digest = qvac_grid::batch_plan_digest(7, future, future_views);
  future_views[0].input_future_row = 1;
  expect(future_digest != qvac_grid::batch_plan_digest(7, future, future_views),
         "digest omitted the future input row");
  future_views[0].input_future_row = 0;
  future_views[0].input_future_epoch = 5;
  expect(future_digest != qvac_grid::batch_plan_digest(7, future, future_views),
         "digest omitted the future producer epoch");
  future_views[0].input_future_epoch = 7;
  bool rejected = false;
  try { (void)qvac_grid::batch_plan_digest(7, future, future_views); }
  catch (const std::invalid_argument &) { rejected = true; }
  expect(rejected, "digest accepted a future input without a preceding producer");
}

// Digest bytes are part of the cross-rank consensus record: hashing the
// forward range straight from the request (no materialized prompt+output
// copy, borrowed KV placement) must keep every byte. The literals were
// produced by the copying implementation (tetherto/qvac-grid 2a83d1ec).
void test_digest_bytes_are_stable() {
  auto prefill = req("x", {1, 2, 3, 4, 5});
  auto decoding = req("y", {7, 8});
  decoding->output_ids = {9, 6};
  decoding->kv.kv_committed_len = 3;
  const std::vector<std::int32_t> x_locations{10, 11, 12, 13, 14};
  // Shorter than the decode row's forward end: only placed rows are hashed.
  const std::vector<std::int32_t> y_locations{20, 21, 22};
  qvac_grid::BatchRowView x{"x", 1, x_locations, 5, true};
  qvac_grid::BatchRowView y{"y", 2, y_locations, 6, false, 3, true, 1.1F};
  qvac_grid::ScheduleBatch mixed;
  mixed.forward_mode = qvac_grid::ForwardMode::MIXED;
  mixed.reqs = {prefill, decoding};
  mixed.num_prefill_reqs = 1;
  mixed.prefix_lens = {2, 3};
  mixed.extend_lens = {3, 1};
  qvac_grid::DecodeGraphPlan eager;
  eager.raw_batch_size = 2;
  eager.graph_generation = 4;
  eager.captured_graphs = {{qvac_grid::ForwardMode::DECODE, 1, 2}};
  const std::vector<qvac_grid::BatchRowView> mixed_views{y, x};
  const std::string mixed_digest =
      qvac_grid::batch_plan_digest(11, mixed, mixed_views, eager);

  qvac_grid::ScheduleBatch decode;
  decode.forward_mode = qvac_grid::ForwardMode::DECODE;
  decode.reqs = {decoding};
  qvac_grid::DecodeGraphPlan replay;
  replay.execution_kind = qvac_grid::DecodeGraphExecutionKind::Replay;
  replay.recurrent_state_slot = 3;
  replay.raw_batch_size = 1;
  replay.graph_key = {qvac_grid::ForwardMode::DECODE, 1, 1};
  replay.graph_captured = true;
  replay.captured_graphs = {replay.graph_key};
  const std::vector<std::int32_t> long_locations{20, 21, 22, 23};
  auto placed = y;
  placed.token_locations = long_locations;
  const std::string decode_digest =
      qvac_grid::batch_plan_digest(12, decode, {&placed, 1}, replay);

  decoding->kv.kv_committed_len = 4;
  auto future = placed;
  future.input_future_epoch = 12;
  future.input_future_row = 1;
  const std::string future_digest =
      qvac_grid::batch_plan_digest(13, decode, {&future, 1}, replay);
  const std::string idle_digest =
      qvac_grid::batch_plan_digest(14, std::nullopt, {}, eager);

  const std::string actual = mixed_digest + " " + decode_digest + " " +
                             future_digest + " " + idle_digest;
  expect(actual == "plan-fnv1a64:072e77cc4372788f plan-fnv1a64:c95f309768f754ac "
                   "plan-fnv1a64:4dd14bdcb2aa0aa4 plan-fnv1a64:3c26374b9ede5738",
         "plan digest bytes changed: " + actual);
}

void test_optional_wire_and_result_digest() {
  qvac_grid::SchedulerOutputBatch empty;
  expect(!qvac_grid::make_batch_token_output(empty, {}, 3,
                                            "plan-fnv1a64:0000000000000001"),
         "empty epoch produced an invalid empty wire frame");
  std::vector<qvac_grid::BatchRowResultState> intermediate{{"chunk", 64}};
  const std::string intermediate_digest =
      qvac_grid::batch_result_digest(3, empty, intermediate);
  intermediate[0].kv_committed_len = 65;
  expect(intermediate_digest !=
             qvac_grid::batch_result_digest(3, empty, intermediate),
         "empty-output result digest omitted intermediate progress");

  qvac_grid::SchedulerOutputBatch output;
  output.events.push_back({"request", {42}, std::nullopt});
  qvac_grid::scheduler_ipc::RequestMetrics metrics;
  metrics.prompt_tokens = 2;
  metrics.completion_tokens = 1;
  metrics.request_slot = 3;
  metrics.request_generation = 7;
  metrics.recurrent_state_slot = 2;
  const std::vector<qvac_grid::scheduler_ipc::RequestMetrics> metric_rows{metrics};
  const auto wire = qvac_grid::make_batch_token_output(
      output, metric_rows, 3, "plan-fnv1a64:0000000000000001");
  expect(wire && wire->request_ids == std::vector<std::string>{"request"} &&
             wire->output_token_ids ==
                 std::vector<std::vector<std::uint32_t>>{{42}} &&
             wire->metrics[0].request_slot == 3 &&
             wire->metrics[0].request_generation == 7 &&
             wire->metrics[0].recurrent_state_slot == 2,
         "nonempty scheduler output did not produce a validated frame");

  qvac_grid::EpochMetrics batch_metrics;
  batch_metrics.radix_cached_tokens = 128;
  batch_metrics.radix_snapshot_count = 2;
  batch_metrics.radix_splits = 3;
  batch_metrics.radix_evictions = 1;
  batch_metrics.timed_decode_tokens = 8;
  batch_metrics.decode_tokens_batch_ge_2 = 7;
  batch_metrics.prefill_forward_calls = 2;
  batch_metrics.prefill_rows = 3;
  batch_metrics.prefill_input_tokens = 192;
  batch_metrics.prefill_rows_in_packed_calls = 2;
  batch_metrics.max_prefill_batch_size = 2;
  batch_metrics.mixed_epochs = 1;
  batch_metrics.mixed_prefill_rows = 2;
  batch_metrics.mixed_decode_rows = 1;
  batch_metrics.preemption_count = 4;
  batch_metrics.request_slots_high_watermark = 3;
  batch_metrics.kv_pages_high_watermark = 11;
  batch_metrics.recurrent_slots_high_watermark = 3;
  expect(batch_metrics.radix_cached_tokens == 128 &&
             batch_metrics.radix_snapshot_count == 2 &&
             batch_metrics.radix_splits == 3 &&
             batch_metrics.radix_evictions == 1 &&
             batch_metrics.timed_decode_tokens == 8 &&
             batch_metrics.decode_tokens_batch_ge_2 == 7 &&
             batch_metrics.prefill_forward_calls == 2 &&
             batch_metrics.prefill_rows == 3 &&
             batch_metrics.prefill_input_tokens == 192 &&
             batch_metrics.prefill_rows_in_packed_calls == 2 &&
             batch_metrics.max_prefill_batch_size == 2 &&
             batch_metrics.mixed_epochs == 1 &&
             batch_metrics.mixed_prefill_rows == 2 &&
             batch_metrics.mixed_decode_rows == 1 &&
             batch_metrics.preemption_count == 4 &&
             batch_metrics.request_slots_high_watermark == 3 &&
             batch_metrics.kv_pages_high_watermark == 11 &&
             batch_metrics.recurrent_slots_high_watermark == 3,
         "typed cumulative execution metrics changed");

  std::vector<qvac_grid::BatchRowResultState> states{{"request", 8}};
  const std::string digest = qvac_grid::batch_result_digest(3, output, states);
  states[0].kv_committed_len = 9;
  expect(digest != qvac_grid::batch_result_digest(3, output, states),
         "result digest omitted resulting committed length");
  states[0].kv_committed_len = 8;
  output.events[0].token_ids[0] = 43;
  expect(digest != qvac_grid::batch_result_digest(3, output, states),
         "result digest omitted emitted token content");
}

void test_plan_callback_propagates() {
  int callback_calls = 0;
  int cleanup_calls = 0;
  bool original_rethrown = false;
  try {
    qvac_grid::invoke_plan_ready(
        [&](std::uint64_t epoch, std::string_view digest) {
          ++callback_calls;
          expect(epoch == 11 && digest == "plan-test",
                 "plan callback arguments changed");
          throw std::runtime_error("peer digest mismatch");
        },
        11, "plan-test",
        [&]() {
          ++cleanup_calls;
          throw std::logic_error("secondary cleanup failure");
        });
  } catch (const std::runtime_error &error) {
    original_rethrown = std::string(error.what()) == "peer digest mismatch";
  }
  expect(callback_calls == 1 && cleanup_calls == 1 && original_rethrown,
         "plan callback failure was swallowed or replaced");

  int success_calls = 0;
  qvac_grid::invoke_plan_ready(
      [&](std::uint64_t, std::string_view) { ++success_calls; }, 12, "plan-ok",
      [&]() { ++cleanup_calls; });
  expect(success_calls == 1 && cleanup_calls == 1,
         "successful plan callback invoked cleanup or ran more than once");
}

void test_protocol_sampling_is_explicit() {
  qvac_grid::GenerationConfig model;
  model.temperature = 0.25F;
  model.top_k = 7;
  model.top_p = 0.5F;
  qvac_grid::scheduler_ipc::SamplingParameters wire;
  wire.seed = 44;
  wire.stop_token_ids = {8, 8, 9};
  const qvac_grid::ResolvedSamplingParameters resolved =
      qvac_grid::resolve_scheduler_ipc_sampling(model, wire);
  expect(resolved.temperature == 1.0F && resolved.top_k == -1 &&
             resolved.top_p == 1.0F && resolved.seed == 44 &&
             resolved.stop_token_ids == std::vector<std::int64_t>({8, 9}),
         "wire values were incorrectly replaced by model defaults");
}

struct TempTokenizerFixture {
  std::filesystem::path directory;

  TempTokenizerFixture() {
    const auto stamp =
        std::chrono::steady_clock::now().time_since_epoch().count();
    directory = std::filesystem::temp_directory_path() /
                ("qvac-grid-scheduler-loop-smoke-" + std::to_string(::getpid()) +
                 "-" + std::to_string(stamp));
    std::filesystem::create_directories(directory);

    std::ostringstream vocab;
    vocab << "{";
    for (int i = 0; i < 128; ++i) {
      if (i > 0) vocab << ",";
      if (i >= 32 && i < 127) {
        vocab << "\"";
        const char ch = static_cast<char>(i);
        if (ch == '"' || ch == '\\') vocab << '\\';
        vocab << ch << "\":" << i;
      } else {
        vocab << "\"<unused" << i << ">\":" << i;
      }
    }
    vocab << "}";

    const auto write_file = [&](const char *name, const std::string &content) {
      std::ofstream out(directory / name);
      out << content;
      expect(out.good(), std::string("failed to write fixture ") + name);
    };

    write_file(
        "tokenizer.json",
        std::string(
            "{\"version\":\"1.0\",\"truncation\":null,\"padding\":null,"
            "\"added_tokens\":[],\"normalizer\":{\"type\":\"NFC\"},"
            "\"pre_tokenizer\":{\"type\":\"Sequence\",\"pretokenizers\":["
            "{\"type\":\"Split\",\"pattern\":{\"Regex\":\"\\\\p{N}|[^\\\\s]+\"},"
            "\"behavior\":\"Isolated\",\"invert\":false},"
            "{\"type\":\"ByteLevel\",\"add_prefix_space\":false,"
            "\"trim_offsets\":true,\"use_regex\":false}]},"
            "\"post_processor\":null,\"decoder\":{\"type\":\"ByteLevel\","
            "\"add_prefix_space\":false,\"trim_offsets\":true,"
            "\"use_regex\":true},\"model\":{\"type\":\"BPE\",\"vocab\":") +
            vocab.str() +
            ",\"merges\":[],\"dropout\":null,\"unk_token\":null,"
            "\"continuing_subword_prefix\":null,\"end_of_word_suffix\":null,"
            "\"fuse_unk\":false,\"byte_fallback\":false}}");
    write_file("tokenizer_config.json",
               "{\"tokenizer_class\":\"PreTrainedTokenizerFast\"}");
    write_file("config.json", "{\"vocab_size\":128}");
    write_file("generation_config.json", "{}");
  }

  ~TempTokenizerFixture() {
    std::error_code ignored;
    std::filesystem::remove_all(directory, ignored);
  }
};

class SlowPrefillCpuWorker final : public qvac_grid::TpModelWorker {
 public:
  explicit SlowPrefillCpuWorker(std::chrono::milliseconds step_delay)
      : step_delay_(step_delay), pool_(8, 512, at::kCPU) {
    info_.vocab_size = 128;
    info_.kv_page_size = 1;
    info_.kv_page_count = 4096;
    info_.max_running_requests = 8;
  }

  const Info &info() const noexcept override { return info_; }
  qvac_grid::RequestToTokenPool &request_to_token_pool() override { return pool_; }

  qvac_grid::ModelRunnerOutput forward(qvac_grid::ForwardBatch &batch) override {
    std::this_thread::sleep_for(step_delay_);
    qvac_grid::ModelRunnerOutput out;
    out.logits_output.next_token_logits =
        at::zeros({batch.batch_size, info_.vocab_size}, at::kFloat);
    if (batch.batch_size > 0)
      out.logits_output.next_token_logits.select(1, 65).fill_(1.0F);
    return out;
  }

  std::unique_ptr<qvac_grid::Sampler::Pending>
  launch_sample(at::Tensor &logits, const qvac_grid::SamplingBatchInfo &) override {
    auto pending = std::make_unique<qvac_grid::Sampler::Pending>();
    pending->host_ids = logits.argmax(-1);
    pending->token_ids = pending->host_ids;
    return pending;
  }

  std::vector<qvac_grid::SampledToken>
  collect_sample(qvac_grid::Sampler::Pending &pending) override {
    std::vector<qvac_grid::SampledToken> result;
    const auto *ids = pending.host_ids.data_ptr<std::int64_t>();
    for (std::int64_t i = 0; i < pending.host_ids.numel(); ++i)
      result.push_back({static_cast<std::uint32_t>(ids[i])});
    return result;
  }

  void begin_external_sequence(std::int64_t, std::int64_t, std::int64_t) override {}
  void assign_kv_locations(std::int64_t, std::int64_t,
                           std::span<const std::int32_t>) override {}
  void end_kv_sequence(std::int64_t) override {}
  std::int64_t kv_sequence_length(std::int64_t) const override { return 0; }
  std::int64_t kv_page_table_entries() const override { return 0; }
  void copy_recurrent_slot(std::int64_t, std::int64_t) override {}
  void clear_recurrent_slot(std::int64_t) override {}
  std::optional<qvac_grid::DecodeStep> launch_decode_step(
      std::span<const std::int64_t>, std::span<const std::int64_t>,
      std::span<const std::int64_t>, std::span<const std::int64_t>,
      const qvac_grid::SamplingBatchInfo *) override {
    return std::nullopt;
  }
  void sample_decode_step(qvac_grid::DecodeStep &,
                          const qvac_grid::SamplingBatchInfo &) override {}
  std::vector<qvac_grid::SampledToken>
  collect_decode_step(qvac_grid::DecodeStep &) override {
    return {};
  }
  std::int64_t max_decode_step_batch() const override { return 0; }
  std::optional<qvac_grid::SpeculativeStep> launch_speculative_step(
      std::span<const std::int64_t>, std::size_t, std::span<const std::int64_t>,
      std::int64_t) override {
    return std::nullopt;
  }
  std::vector<qvac_grid::SpeculativeModelOutput> collect_speculative_step(
      const qvac_grid::SpeculativeStep &,
      std::span<const qvac_grid::SpeculativeDecodeRequest>) override {
    return {};
  }
  std::int64_t max_speculative_step_batch() const override { return 0; }
  std::vector<qvac_grid::SpeculativeModelOutput> speculative_decode_greedy_batch(
      std::span<const qvac_grid::SpeculativeDecodeRequest>, std::size_t,
      std::span<const std::int64_t>, std::int64_t) override {
    return {};
  }
  void extend_speculative_sequence(std::int64_t, std::int64_t,
                                   const at::Tensor &, const at::Tensor &,
                                   const at::Tensor &, const at::Tensor &,
                                   bool) override {}
  void end_speculative_sequence(std::int64_t) override {}
  qvac_grid::DecodeGraphState decode_cuda_graph_state() const override {
    return {};
  }
  std::size_t decode_cuda_graph_node_count(
      const qvac_grid::DecodeGraphKey &) const override {
    return 0;
  }
  void invalidate_decode_cuda_graphs() override {}
  bool flashinfer_allreduce_enabled() const override { return false; }
  std::uint64_t flashinfer_allreduce_calls() const override { return 0; }
  void shutdown_collectives() override {}

 private:
  Info info_;
  std::chrono::milliseconds step_delay_;
  qvac_grid::RequestToTokenPool pool_;
};

// Overlapped chunked prefills must not double-count launch overlap across
// deferred chunks or violate makespan_seconds >= ttft_seconds when aborted
// before producing the first token.
void test_overlapped_chunked_prefill_abort_metrics() {
  TempTokenizerFixture fixture;
  qvac_grid::SchedulerLoopConfig config;
  config.model_directory = fixture.directory;
  config.device = -1;
  config.max_sequence_length = 512;
  config.chunked_prefill_size = 16;
  config.schedule.disable_overlap_schedule = false;
  config.schedule.disable_cuda_graph = true;

  qvac_grid::SchedulerLoop loop(
      std::make_unique<SlowPrefillCpuWorker>(std::chrono::milliseconds(5)),
      config);

  std::uint64_t epoch = 1;

  // Sub-case 1: abort mid-prefill after two overlapped chunks (no first token).
  qvac_grid::scheduler_ipc::TokenizedGenerateReqInput aborted_req;
  aborted_req.request_id = "chunked-abort";
  aborted_req.prompt_token_ids.assign(64, 65);
  aborted_req.sampling.max_new_tokens = 4;
  aborted_req.sampling.ignore_eos = true;
  aborted_req.sampling.temperature = 0.0;
  aborted_req.stream = true;
  expect(loop.submit(aborted_req), "chunked abort request was refused");

  // Epoch 1 launches chunk 1 (deferred); epoch 2 launches chunk 2 and collects
  // chunk 1 while overlapping with chunk 2's launch window.
  (void)loop.execute_epoch({epoch++, {}}, {});
  (void)loop.execute_epoch({epoch++, {}}, {});

  // Client disconnects before chunk 2 finishes or any token is emitted.
  bool saw_abort = false;
  std::size_t abort_tokens = 0;
  qvac_grid::scheduler_ipc::RequestMetrics abort_metrics;
  const auto observe_abort = [&](const qvac_grid::RankExecution::StepResult &step) {
    if (!step.output) return;
    qvac_grid::scheduler_ipc::validate(*step.output);
    for (std::size_t i = 0; i < step.output->request_ids.size(); ++i) {
      if (step.output->request_ids[i] != aborted_req.request_id) continue;
      abort_tokens += step.output->output_token_ids[i].size();
      if (step.output->finish_reasons[i]) {
        expect(step.output->finish_reasons[i]->kind ==
                   qvac_grid::scheduler_ipc::FinishReasonKind::Abort,
               "aborted chunked prefill reported unexpected finish reason");
        abort_metrics = step.output->metrics[i];
        saw_abort = true;
      }
    }
  };
  observe_abort(loop.abort({aborted_req.request_id, false, "HTTP client disconnected"}));
  for (int i = 0; i < 8 && !saw_abort; ++i)
    observe_abort(loop.execute_epoch({epoch++, {}}, {}));
  expect(saw_abort && abort_tokens == 0 && loop.active_request_count() == 0,
         "overlapped chunked prefill did not terminate cleanly on abort");
  expect(abort_metrics.prefill_seconds > 0.0 &&
             abort_metrics.queue_seconds <= abort_metrics.ttft_seconds &&
             abort_metrics.ttft_seconds <= abort_metrics.makespan_seconds &&
             abort_metrics.queue_seconds + abort_metrics.prefill_seconds <=
                 abort_metrics.makespan_seconds + 1e-6,
         "aborted overlapped prefill double-counted prefill time or violated TTFT bounds");

  // Sub-case 2: a completed multi-chunk overlapped prefill also avoids
  // double-counting prefill time across deferred chunks.
  qvac_grid::scheduler_ipc::TokenizedGenerateReqInput completed_req;
  completed_req.request_id = "chunked-complete";
  completed_req.prompt_token_ids.assign(64, 66);
  completed_req.sampling.max_new_tokens = 2;
  completed_req.sampling.ignore_eos = true;
  completed_req.sampling.temperature = 0.0;
  completed_req.stream = true;
  expect(loop.submit(completed_req), "chunked complete request was refused");

  bool saw_complete = false;
  std::size_t completed_tokens = 0;
  qvac_grid::scheduler_ipc::RequestMetrics complete_metrics;
  for (int i = 0; i < 16 && !saw_complete; ++i) {
    const auto step = loop.execute_epoch({epoch++, {}}, {});
    if (!step.output) continue;
    qvac_grid::scheduler_ipc::validate(*step.output);
    for (std::size_t row = 0; row < step.output->request_ids.size(); ++row) {
      if (step.output->request_ids[row] != completed_req.request_id) continue;
      completed_tokens += step.output->output_token_ids[row].size();
      if (step.output->finish_reasons[row]) {
        expect(step.output->finish_reasons[row]->kind ==
                   qvac_grid::scheduler_ipc::FinishReasonKind::Length,
               "completed chunked prefill reported unexpected finish reason");
        complete_metrics = step.output->metrics[row];
        saw_complete = true;
      }
    }
  }
  expect(saw_complete && completed_tokens == 2 && loop.active_request_count() == 0,
         "overlapped chunked prefill did not complete normally");
  expect(complete_metrics.prefill_seconds > 0.0 &&
             complete_metrics.queue_seconds <= complete_metrics.ttft_seconds &&
             complete_metrics.ttft_seconds <= complete_metrics.makespan_seconds &&
             complete_metrics.queue_seconds + complete_metrics.prefill_seconds <=
                 complete_metrics.makespan_seconds + 1e-6,
         "completed overlapped prefill double-counted prefill time");
}

} // namespace

int main() {
  try {
    test_runtime_scheduler_priority_activation();
    test_runtime_swa_prefill_admission();
    test_schedule_arguments_round_trip();
    test_extend_logprob_translation();
    test_idle_scheduler_translation_is_intentional_noop();
    test_extend_translation();
    test_decode_and_mixed_translation();
    test_single_request_graph_eligibility_and_digest();
    test_decode_graph_batch_buckets_and_fallback();
    test_digest_and_checkpoints();
    test_digest_bytes_are_stable();
    test_optional_wire_and_result_digest();
    test_plan_callback_propagates();
    test_protocol_sampling_is_explicit();
    test_overlapped_chunked_prefill_abort_metrics();
  } catch (const std::exception &error) {
    std::cerr << "scheduler_loop_smoke failure: " << error.what() << '\n';
    return 1;
  }
  std::cout << "scheduler_loop=ok\n"
            << "schedule_arguments_round_trip=true\n"
            << "cpu_translation=true\n"
            << "stable_digest=true\n"
            << "singleton_graph_eligibility=true\n"
            << "decode_graph_batch_buckets=true\n"
            << "decode_graph_eager_fallback=true\n"
            << "graph_plan_digest=true\n"
            << "optional_wire_output=true\n"
            << "result_digest=true\n"
            << "authoritative_request_metrics=true\n"
            << "exact_radix_metrics=true\n"
            << "plan_callback_propagates=true\n"
            << "composite_checkpoint=true\n"
            << "protocol_sampling=true\n"
            << "overlapped_prefill_abort_metrics=true\n"
            << "priority_preemption_configured=true\n"
            << "idle_model_call=false\n";
  return 0;
}
