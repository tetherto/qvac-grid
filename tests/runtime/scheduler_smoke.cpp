#include "qvac_grid/scheduler/scheduler.h"
#include "qvac_grid/sampling/grammar_accept.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#ifndef QVAC_GRID_FORWARD_BATCH_HEADER
#error "QVAC_GRID_FORWARD_BATCH_HEADER must name include/qvac_grid/model_executor/forward_batch.h"
#endif

namespace {

using qvac_grid::AddReqResult;
using qvac_grid::DecodeResult;
using qvac_grid::ExtendRange;
using qvac_grid::NextBatchPlan;
using qvac_grid::NewTokenRatioTracker;
using qvac_grid::PrefillAdder;
using qvac_grid::PrefillConfig;
using qvac_grid::PrefillResult;
using qvac_grid::Req;
using qvac_grid::ReqPtr;
using qvac_grid::ResourceObservation;
using qvac_grid::RetractionPolicy;
using qvac_grid::Scheduler;
using qvac_grid::ScheduleBatch;
using qvac_grid::SchedulerConfig;
using qvac_grid::ForwardMode;

void expect(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

ReqPtr make_req(const std::string& rid, std::int64_t input_len,
                std::int64_t max_new_tokens = 8) {
  std::vector<std::int64_t> input;
  for (std::int64_t i = 0; i < input_len; ++i) {
    input.push_back(i);
  }
  return std::make_shared<Req>(rid, std::move(input), max_new_tokens);
}

ResourceObservation resources(std::int64_t kv,
                              std::int64_t request_slots = 256,
                              std::int64_t recurrent_slots = -1,
                              std::int64_t prefill_workspace_tokens = 16384) {
  return ResourceObservation{
      .available_kv_tokens = kv,
      .available_request_slots = request_slots,
      .available_recurrent_slots = recurrent_slots,
      .available_prefill_workspace_tokens = prefill_workspace_tokens,
  };
}

ScheduleBatch require_batch(const NextBatchPlan& plan,
                             ForwardMode mode,
                             const std::string& label) {
  expect(plan.batch_to_run.has_value(), label + ": missing batch");
  expect(plan.batch_to_run->forward_mode == mode,
         label + ": wrong mode");
  return *plan.batch_to_run;
}

std::vector<PrefillResult> final_results(
    const ScheduleBatch& batch, std::int64_t first_token = 100) {
  std::vector<PrefillResult> results;
  for (std::size_t i = 0; i < batch.num_prefill_reqs; ++i) {
    const ReqPtr& req = batch.reqs[i];
    if (req->extend_range &&
        req->extend_range->end >= req->sequence_length()) {
      results.push_back(PrefillResult{
          .rid = req->rid,
          .token_id = first_token + static_cast<std::int64_t>(i),
      });
    }
  }
  return results;
}

void admit_all(Scheduler& scheduler, const std::vector<ReqPtr>& reqs,
               ResourceObservation observation = resources(2000)) {
  for (const ReqPtr& req : reqs) {
    expect(scheduler.submit(req), "setup submit failed");
  }
  ScheduleBatch batch = require_batch(
      scheduler.get_next_batch_to_run(observation),
      ForwardMode::EXTEND, "setup prefill");
  expect(batch.reqs.size() == reqs.size(), "setup did not admit all");
  (void)scheduler.complete_prefill(batch, final_results(batch));
}

void test_names_coexist_and_policy() {
  ScheduleBatch lifecycle_batch;
  expect(lifecycle_batch.forward_mode == ForwardMode::IDLE,
         "scheduler lifecycle batch default mode is wrong");
  auto a = make_req("a", 12);
  auto b = make_req("b", 12);
  auto c = make_req("c", 12);
  a->queue_sequence = 0;
  b->queue_sequence = 1;
  c->queue_sequence = 2;
  a->priority = 1;
  b->priority = 3;
  c->priority = 3;
  std::vector<ReqPtr> queue{c, a, b};

  qvac_grid::SchedulePolicy priority(qvac_grid::SchedulePolicyKind::kFcfs, true,
                               false);
  priority.calc_priority(queue);
  expect(queue == std::vector<ReqPtr>({b, c, a}),
         "priority FCFS tie order is wrong");
  const std::unordered_map<std::string, std::int64_t> matches{
      {"a", 2}, {"b", 8}, {"c", 8}};
  qvac_grid::SchedulePolicy lpm(
      qvac_grid::SchedulePolicyKind::kLongestPrefixMatch);
  lpm.calc_priority(queue, [&](const Req& req) {
    return qvac_grid::PrefixObservation{matches.at(req.rid)};
  });
  expect(queue == std::vector<ReqPtr>({b, c, a}),
         "LPM stable tie order is wrong");
}

void test_explicit_speculative_commit_and_grammar_abort() {
  SchedulerConfig config;
  config.prefill_decode_interval = 0;
  config.decode_reserve_tokens = 4;
  Scheduler scheduler(config);
  auto failed = make_req("grammar-failure", 4, 16);
  auto healthy = make_req("healthy", 4, 16);
  admit_all(scheduler, {failed, healthy});
  auto batch = require_batch(scheduler.get_next_batch_to_run(resources(100)),
                            ForwardMode::DECODE, "zero prefix");
  DecodeResult zero{failed->rid};
  zero.committed_tokens = 0;
  (void)scheduler.complete_decode(batch, {zero, DecodeResult{healthy->rid, 102}});
  expect(failed->kv.kv_committed_len == 4 && healthy->kv.kv_committed_len == 5,
         "zero retained prefix was treated as a one-token decode");
  batch = require_batch(scheduler.get_next_batch_to_run(resources(100)),
                        ForwardMode::DECODE, "grammar abort");
  zero.finished_reason = qvac_grid::grammar_accept_finish("Grammar accept_token failed: invalid token");
  const auto output = scheduler.complete_decode(batch, {zero, DecodeResult{healthy->rid, 103}});
  expect(failed->finished() && !healthy->finished() && output.releases.size() == 1 &&
             output.releases[0].rid == failed->rid && healthy->output_ids.back() == 103 &&
             failed->finished_reason->status_code == 500 &&
             failed->finished_reason->err_type == "InternalServerError",
         "grammar abort lost the healthy row or its typed failure");
}

void test_strict_budget_and_slots() {
  PrefillConfig config;
  config.page_size = 4;
  config.max_prefill_tokens = 64;
  ScheduleBatch running;

  auto boundary = make_req("boundary", 4, 4);
  PrefillAdder exact(config, resources(12), running);
  expect(exact.add_one_req(boundary) == AddReqResult::kNoToken,
         "strict capacity boundary was admitted");

  auto no_recurrent = make_req("no-recurrent", 4, 4);
  PrefillAdder recurrent_full(config, resources(100, 1, 0), running);
  expect(recurrent_full.add_one_req(no_recurrent) ==
             AddReqResult::kOther,
         "recurrent slots were not enforced independently");

  auto cache_evictable = make_req("cache-evictable", 4, 4);
  ResourceObservation reclaimable = resources(0);
  reclaimable.evictable_kv_tokens = 20;
  PrefillAdder evictable_adder(config, reclaimable, running);
  expect(evictable_adder.add_one_req(cache_evictable) ==
             AddReqResult::kContinue,
         "radix-evictable KV capacity was ignored by admission");

  config.chunked_prefill_size = 4;
  auto continuation = make_req("continuation", 8, 2);
  continuation->num_matched_prefix_tokens = 4;
  continuation->kv.request_slot_reserved = true;
  continuation->kv.recurrent_slot_reserved = true;
  continuation->kv.cache_protected_len = 0;
  continuation->kv.kv_committed_len = 4;
  continuation->kv.kv_allocated_len = 4;
  PrefillAdder continuation_adder(config, resources(100, 0, 0), running);
  expect(!continuation_adder.add_chunked_req(continuation) &&
             continuation_adder.reservations()[0].request_slots == 0 &&
             continuation_adder.reservations()[0].recurrent_slots == 0,
         "owned chunk continuation consumed a new slot");

  config.chunked_prefill_size = 8;
  config.mixed_decode_tokens = 1;
  auto mixed_continuation = make_req("mixed-continuation", 24, 2);
  mixed_continuation->num_matched_prefix_tokens = 4;
  mixed_continuation->kv.request_slot_reserved = true;
  mixed_continuation->kv.recurrent_slot_reserved = true;
  mixed_continuation->kv.kv_committed_len = 4;
  mixed_continuation->kv.kv_allocated_len = 4;
  PrefillAdder mixed_adder(config, resources(100, 0, 0), running);
  expect(mixed_adder.add_chunked_req(mixed_continuation) ==
                 mixed_continuation &&
             mixed_continuation->extend_range &&
             mixed_continuation->extend_range->begin == 4 &&
             mixed_continuation->extend_range->end == 8,
         "mixed decode budget produced an unaligned chunk continuation");
}

void test_separate_swa_and_decode_verify_reservations() {
  PrefillConfig config;
  config.page_size = 256;
  config.max_prefill_tokens = 1024;
  // A hybrid sliding-window model: PrefillAdder's SWA budget for a one-token
  // prompt (a page once rounded) with one new token is
  // max(256 - 128, 0) + min(256 + 1, 128) + 256 = 512 tokens, admitted
  // strictly below rem_swa_tokens.
  config.sliding_window_size = 128;
  config.swa_pool_tokens = 4096;
  ScheduleBatch running;

  ResourceObservation no_swa = resources(4096);
  no_swa.available_swa_tokens = 0;
  auto blocked = make_req("swa-blocked", 1, 1);
  PrefillAdder blocked_adder(config, no_swa, running);
  expect(blocked_adder.add_one_req(blocked) == AddReqResult::kNoToken,
         "prefill ignored exhausted SWA capacity");

  ResourceObservation one_swa_page = no_swa;
  one_swa_page.available_swa_tokens = 256;
  auto short_page = make_req("swa-short", 1, 1);
  PrefillAdder short_adder(config, one_swa_page, running);
  expect(short_adder.add_one_req(short_page) == AddReqResult::kNoToken,
         "one SWA page admitted a request whose window needs a page more");
  ResourceObservation three_swa_pages = no_swa;
  three_swa_pages.available_swa_tokens = 768;
  auto admitted = make_req("swa-admitted", 1, 1);
  PrefillAdder admitted_adder(config, three_swa_pages, running);
  expect(admitted_adder.add_one_req(admitted) == AddReqResult::kContinue,
         "three SWA pages did not admit a one-token request");
  expect(admitted_adder.rem_swa_tokens() == 768 - 512,
         "the admission did not take its SWA budget");
  ResourceObservation evictable_swa = no_swa;
  evictable_swa.evictable_swa_tokens = 768;
  auto evicted = make_req("swa-evictable", 1, 1);
  PrefillAdder evicted_adder(config, evictable_swa, running);
  expect(evicted_adder.add_one_req(evicted) == AddReqResult::kContinue,
         "evictable SWA capacity was ignored");

  ScheduleBatch prefix_owned;
  auto prefix_request = make_req("prefix-owned", 512, 8);
  prefix_request->kv.cache_protected_len = 256;
  prefix_request->kv.kv_committed_len = 512;
  prefix_request->kv.kv_allocated_len = 256;
  prefix_owned.reqs = {prefix_request};
  expect(prefix_owned.new_tokens_required_next_decode(256, 1) == 256,
         "protected-prefix units suppressed a required decode page");

  ScheduleBatch verify;
  for (const std::int64_t committed : {252, 255, 256}) {
    auto request =
        make_req("verify-" + std::to_string(committed), committed, 8);
    request->kv.kv_committed_len = committed;
    request->kv.kv_allocated_len = 256;
    verify.reqs.push_back(std::move(request));
  }
  expect(verify.new_tokens_required_next_decode(256, 6) == 768,
         "six-token verify window did not reserve each boundary page");
}

void test_prefill_workspace_admission() {
  PrefillConfig config;
  config.page_size = 4;
  config.max_prefill_tokens = 64;
  config.chunked_prefill_size = 64;
  ScheduleBatch running;
  auto request = make_req("workspace", 20, 4);
  PrefillAdder adder(config, resources(256, 8, -1, 8), running);
  expect(adder.add_one_req(request) != AddReqResult::kNoToken,
         "workspace-bounded request was mistaken for KV exhaustion");
  expect(request->extend_range && request->extend_range->begin == 0 &&
             request->extend_range->end == 8 &&
             adder.reservations().size() == 1 &&
             adder.reservations().front().prefill_workspace_tokens == 8,
         "prefill admission exceeded its activation workspace");
  expect(adder.budget_state() == AddReqResult::kOther,
         "exhausted prefill workspace remained schedulable");

  config.mixed_decode_tokens = 3;
  auto mixed_request = make_req("mixed-workspace", 20, 4);
  PrefillAdder mixed_adder(config, resources(256, 8, -1, 8), running);
  expect(mixed_adder.add_one_req(mixed_request) != AddReqResult::kNoToken,
         "mixed workspace request was mistaken for KV exhaustion");
  expect(mixed_request->extend_range &&
             mixed_request->extend_range->begin == 0 &&
             mixed_request->extend_range->end == 4 &&
             mixed_adder.reservations().front().prefill_workspace_tokens == 4,
         "mixed decode rows were not reserved from prefill workspace");
  const std::size_t reservation_count = mixed_adder.reservations().size();
  auto overflow_request = make_req("mixed-overflow", 4, 4);
  expect(mixed_adder.add_one_req(overflow_request) == AddReqResult::kOther &&
             mixed_adder.reservations().size() == reservation_count,
         "mixed batch overcommitted its activation workspace");
}

void test_exact_chunk_fill_admission() {
  // V4.1-like pages: a 90-token prompt costs a whole 256-token page of the
  // 4096-token chunk by default (16 per step); exact fill charges 90 (45).
  for (const bool exact : {false, true}) {
    PrefillConfig config;
    config.page_size = 256;
    config.max_prefill_tokens = 16384;
    config.chunked_prefill_size = 4096;
    config.exact_chunk_fill = exact;
    ScheduleBatch running;
    PrefillAdder adder(config, resources(1 << 20, 256, -1, 1 << 16), running);
    std::size_t admitted = 0;
    for (int i = 0; i < 64; ++i) {
      if (adder.add_one_req(make_req("short-" + std::to_string(i), 90, 8)) !=
          AddReqResult::kContinue) {
        admitted = adder.can_run_list().size();
        break;
      }
    }
    expect(admitted == (exact ? 45u : 16u), "chunk budget admitted " +
           std::to_string(admitted) + " short requests (exact=" + std::to_string(exact) + ")");
    for (const auto& reservation : adder.reservations())
      expect(reservation.budget_kv_tokens == 512, "KV reservation lost its page rounding");
    // The step's remaining 46 tokens cannot start a page-aligned cut.
    auto long_request = make_req("long", 5000, 8);
    if (exact)
      expect(adder.add_one_req(long_request) == AddReqResult::kOther &&
                 !long_request->extend_range,
             "exact fill cut a chunk below one page");
  }
  // A long prompt behind short ones is cut on the page grid.
  PrefillConfig config;
  config.page_size = 256;
  config.max_prefill_tokens = 16384;
  config.chunked_prefill_size = 4096;
  config.exact_chunk_fill = true;
  ScheduleBatch running;
  PrefillAdder adder(config, resources(1 << 20, 256, -1, 1 << 16), running);
  for (int i = 0; i < 10; ++i)
    expect(adder.add_one_req(make_req("lead-" + std::to_string(i), 90, 8)) ==
               AddReqResult::kContinue, "short lead request refused");
  auto long_request = make_req("long", 5000, 8);
  (void)adder.add_one_req(long_request);
  expect(long_request->extend_range && long_request->extend_range->begin == 0 &&
             long_request->extend_range->end == 3072 &&
             adder.new_chunked_req() == long_request,
         "exact fill did not cut the long prompt at a page boundary");
}

void test_prefill_only_completion() {
  for (const std::int64_t chunk : {4, 64}) {
    SchedulerConfig config;
    config.prefill_decode_interval = 0;
    config.prefill.page_size = 1;
    config.prefill.max_prefill_tokens = 64;
    config.prefill.chunked_prefill_size = chunk;
    Scheduler scheduler(config);
    auto req = make_req("prefill-only", 10, 0);
    expect(scheduler.submit(req), "prefill-only submit failed");
    while (!req->finished()) {
      const auto batch = require_batch(scheduler.get_next_batch_to_run(resources(100)),
                                       ForwardMode::EXTEND, "prefill-only");
      const bool final = req->extend_range->end == req->sequence_length();
      const auto output = scheduler.complete_prefill(batch,
          final ? std::vector<PrefillResult>{{.rid = req->rid}} : std::vector<PrefillResult>{});
      expect(req->output_ids.empty() && req->sampling_offset == 0,
             "prefill-only emitted a token or advanced RNG");
      expect(output.events.size() == (final ? 1U : 0U) &&
                 output.releases.size() == (final ? 1U : 0U),
             "prefill-only completion/release did not follow final chunk");
      if (final)
        expect(output.events.front().token_ids.empty() &&
                   req->finished_reason->kind == qvac_grid::FinishReason::Kind::kLength &&
                   output.releases.front().kv_tokens == 10 &&
                   output.releases.front().request_slots == 1,
               "prefill-only must finish by length with no output");
    }
    expect(req->kv.is_released() &&
               !scheduler.get_next_batch_to_run(resources(100)).batch_to_run,
           "prefill-only retained live resources or entered decode");
  }
}

void test_chunk_tokens_and_ownership() {
  SchedulerConfig config;
  config.prefill_decode_interval = 0;  // Explicit admission cadence.
  config.prefill.page_size = 4;
  config.prefill.max_prefill_tokens = 64;
  config.prefill.chunked_prefill_size = 4;
  Scheduler scheduler(config);
  auto req = make_req("chunk", 10, 4);
  expect(scheduler.submit(req), "chunk submit failed");

  std::int64_t conservative = 0;
  for (int chunk = 0; chunk < 2; ++chunk) {
    ScheduleBatch batch = require_batch(
        scheduler.get_next_batch_to_run(resources(100)),
        ForwardMode::EXTEND, "intermediate chunk");
    conservative += batch.reservations[0].budget_kv_tokens;
    const auto output = scheduler.complete_prefill(
        batch, {PrefillResult{.rid = "chunk", .token_id = 999}});
    expect(output.empty() && req->output_ids.empty(),
           "intermediate chunk emitted a sampled token");
  }

  ScheduleBatch final = require_batch(
      scheduler.get_next_batch_to_run(resources(100)),
      ForwardMode::EXTEND, "final chunk");
  conservative += final.reservations[0].budget_kv_tokens;
  const auto output = scheduler.complete_prefill(
      final, {PrefillResult{.rid = "chunk", .token_id = 77,
                            .rng_advance = 3}});
  expect(output.events.size() == 1 &&
             output.events[0].token_ids ==
                 std::vector<std::int64_t>{77} &&
             req->output_ids == std::vector<std::int64_t>{77} &&
             req->sampling_offset == 3,
         "final prefill did not emit the first token");
  expect(req->kv.kv_committed_len == 10 &&
             req->kv.kv_allocated_len == 12 &&
             conservative == 24,
         "actual KV ownership included repeated safety pages");

  const NextBatchPlan pending = scheduler.abort_request("chunk");
  expect(pending.releases.empty() && pending.output.empty() &&
             req->abort_pending,
         "running chunk abort did not wait for its next step");
  const ScheduleBatch decode = require_batch(
      scheduler.get_next_batch_to_run(resources(100)),
      ForwardMode::DECODE, "chunk abort step");
  const auto aborted = scheduler.complete_decode(
      decode, {DecodeResult{.rid = req->rid, .token_id = 88}});
  expect(aborted.releases.size() == 1 &&
             aborted.releases[0].kv_tokens == 12 &&
             aborted.releases[0].kv_tokens < conservative,
         "deferred release over-counted conservative admission margin");
}

void test_chunked_request_stash_and_admission_gate() {
  SchedulerConfig config;
  config.prefill_decode_interval = 0;  // Explicit admission cadence.
  config.prefill.page_size = 4;
  config.prefill.max_prefill_tokens = 64;
  config.prefill.chunked_prefill_size = 4;
  config.max_running_requests = 1;
  Scheduler scheduler(config);
  auto chunked = make_req("stashed-chunk", 8, 4);
  auto waiting = make_req("waiting-behind-chunk", 4, 4);
  expect(scheduler.submit(chunked), "chunk gate submit failed");

  ScheduleBatch middle = require_batch(
      scheduler.get_next_batch_to_run(resources(100)),
      ForwardMode::EXTEND, "chunk gate middle");
  expect(middle.reqs == std::vector<ReqPtr>{chunked} &&
             middle.chunked_req == chunked &&
             !middle.contains_last_prefill_chunk,
         "middle chunk lifecycle metadata is wrong");
  expect(scheduler.complete_prefill(middle, {}).empty(),
         "middle chunk unexpectedly emitted output");
  expect(chunked->kv.kv_committed_len == 4 &&
             chunked->kv.request_slot_reserved,
         "scheduled middle chunk was not retained");

  expect(scheduler.submit(waiting), "chunk gate waiting submit failed");
  ScheduleBatch last = require_batch(
      scheduler.get_next_batch_to_run(resources(100, 0, -1)),
      ForwardMode::EXTEND, "chunk gate final");
  expect(last.reqs == std::vector<ReqPtr>{chunked} &&
             last.prefix_lens == std::vector<std::int64_t>{4} &&
             last.reservations[0].request_slots == 0 &&
             // The exhausted chunk budget is checked before the
             // request-row gate, so batch_is_full is not latched here.
             last.contains_last_prefill_chunk && !last.batch_is_full &&
             scheduler.waiting_queue() == std::vector<ReqPtr>{waiting},
         "retained chunk did not bypass admission or gate the waiting row");
}

void test_admission_rows_and_empty_no_token_latch() {
  SchedulerConfig config;
  config.prefill_decode_interval = 0;
  int matches = 0;
  qvac_grid::AdmissionHooks hooks;
  hooks.match_prefix = [&](Req&) { ++matches; };
  Scheduler scheduler(config, {}, hooks);
  auto req = make_req("waiting-for-kv", 4, 4);
  expect(scheduler.submit(req), "empty latch submit failed");
  const auto empty = scheduler.get_next_batch_to_run(resources(0, 1));
  expect(!empty.batch_to_run && !empty.running_batch.batch_is_full && matches == 1,
         "NO_TOKEN latched admission with no runnable request");
  const auto no_rows = scheduler.get_next_batch_to_run(resources(100, 0));
  expect(!no_rows.batch_to_run && matches == 1,
         "exhausted row budget performed a prefix lookup");
  (void)require_batch(scheduler.get_next_batch_to_run(resources(100, 1)),
                     ForwardMode::EXTEND, "capacity recovered");

  config.max_running_requests = 2;
  config.prefill.chunked_prefill_size = 8;
  Scheduler chunk_scheduler(config);
  auto chunk = make_req("held-row", 12, 4);
  auto waiting = make_req("fresh-row", 2, 4);
  expect(chunk_scheduler.submit(chunk), "held-row submit failed");
  const auto first = require_batch(chunk_scheduler.get_next_batch_to_run(resources(100, 2)),
                                  ForwardMode::EXTEND, "held-row first chunk");
  (void)chunk_scheduler.complete_prefill(first, {});
  expect(chunk_scheduler.submit(waiting), "fresh-row submit failed");
  const auto second = require_batch(chunk_scheduler.get_next_batch_to_run(resources(100, 1)),
                                   ForwardMode::EXTEND, "held plus fresh row");
  expect(second.reqs.size() == 2 && second.reservations[0].request_slots == 0 &&
             second.reservations[1].request_slots == 1,
         "continuing chunk consumed its held request row twice");
}

void test_mixed_construction_and_results() {
  SchedulerConfig config;
  config.prefill_decode_interval = 0;  // Explicit admission cadence.
  config.prefill.page_size = 4;
  config.prefill.max_prefill_tokens = 64;
  config.enable_mixed_prefill_decode = true;
  Scheduler scheduler(config);
  auto running = make_req("running", 4, 5);
  admit_all(scheduler, {running});
  expect(running->output_ids == std::vector<std::int64_t>{100} &&
             running->kv.kv_committed_len == 4,
         "setup first token semantics are wrong");

  auto incoming = make_req("incoming", 4, 5);
  expect(scheduler.submit(incoming), "mixed incoming submit failed");
  ScheduleBatch mixed = require_batch(
      scheduler.get_next_batch_to_run(resources(100)),
      ForwardMode::MIXED, "mixed plan");
  expect(mixed.num_prefill_reqs == 1 &&
             mixed.reqs == std::vector<ReqPtr>({incoming, running}) &&
             mixed.prefix_lens == std::vector<std::int64_t>({0, 4}) &&
             mixed.extend_lens == std::vector<std::int64_t>({4, 1}) &&
             scheduler.running_batch().reqs ==
                 std::vector<ReqPtr>{running},
         "mixed row order, ranges, or ownership are wrong");

  const auto output = scheduler.complete_mixed(
      mixed, {PrefillResult{.rid = "incoming", .token_id = 200}},
      {DecodeResult{.rid = "running", .token_id = 101}});
  expect(output.events.size() == 2 &&
             output.events[0].rid == "incoming" &&
             output.events[1].rid == "running" &&
             incoming->output_ids == std::vector<std::int64_t>{200} &&
             incoming->kv.kv_committed_len == 4 &&
             running->output_ids ==
                 std::vector<std::int64_t>({100, 101}) &&
             running->kv.kv_committed_len == 5 &&
             running->kv.kv_allocated_len == 8,
         "mixed completion mishandled sampled results or KV commit");
  expect(scheduler.running_batch().reqs ==
             std::vector<ReqPtr>({running, incoming}),
         "mixed completion did not merge final prefill ownership");
}

Scheduler make_preemption_scheduler(std::int64_t threshold) {
  SchedulerConfig config;
  config.prefill_decode_interval = 0;  // Explicit admission cadence.
  config.prefill.page_size = 4;
  config.prefill.max_prefill_tokens = 64;
  config.prefill.priority_preemption_threshold = threshold;
  config.enable_priority_preemption = true;
  config.max_running_requests = 1;
  return Scheduler(config);
}

void test_priority_preemption_atomicity() {
  Scheduler scheduler = make_preemption_scheduler(1);
  auto victim = make_req("victim", 4, 100);
  victim->priority = 0;
  admit_all(scheduler, {victim});
  auto incoming = make_req("incoming", 4, 10);
  incoming->priority = 2;
  expect(scheduler.submit(incoming), "preemption submit failed");

  NextBatchPlan plan =
      scheduler.get_next_batch_to_run(resources(100, 0, -1));
  ScheduleBatch prefill = require_batch(
      plan, ForwardMode::EXTEND, "priority preemption");
  expect(prefill.reqs == std::vector<ReqPtr>{incoming} &&
             plan.releases.size() == 1 &&
             plan.releases[0].rid == "victim" &&
             scheduler.waiting_queue() ==
                 std::vector<ReqPtr>{victim} &&
             victim->kv.is_released(),
         "priority preemption did not release/requeue exactly once");

  Scheduler blocked = make_preemption_scheduler(2);
  auto protected_req = make_req("protected", 4, 100);
  protected_req->priority = 0;
  admit_all(blocked, {protected_req});
  auto not_high_enough = make_req("not-high-enough", 4, 10);
  not_high_enough->priority = 2;
  expect(blocked.submit(not_high_enough),
         "blocked preemption submit failed");
  NextBatchPlan blocked_plan =
      blocked.get_next_batch_to_run(resources(100, 0, -1));
  expect(blocked_plan.releases.empty() &&
             blocked.running_batch().reqs ==
                 std::vector<ReqPtr>{protected_req} &&
             blocked.waiting_queue() ==
                 std::vector<ReqPtr>{not_high_enough} &&
             blocked_plan.batch_to_run->forward_mode ==
                 ForwardMode::DECODE,
         "failed threshold validation mutated scheduler ownership");
}

void test_priority_preemption_thresholds_ties_and_atomicity() {
  PrefillConfig config;
  config.page_size = 4;
  config.max_prefill_tokens = 64;
  config.new_token_ratio = 0.0;
  ScheduleBatch running;
  auto older = make_req("older", 4, 1);
  auto newer = make_req("newer", 4, 1);
  for (const ReqPtr& req : {older, newer}) {
    req->priority = 1;
    req->kv.request_slot_reserved = true;
    req->kv.kv_allocated_len = 12;
  }
  older->queue_sequence = 1;
  newer->queue_sequence = 2;
  running.reqs = {older, newer};
  auto incoming = make_req("tie-incoming", 4, 0);
  incoming->priority = 2;

  PrefillAdder tie_adder(config, resources(0, 0, -1), running);
  const auto tie_victims = tie_adder.plan_preemption(incoming, true);
  expect(tie_victims == std::vector<ReqPtr>{newer},
         "equal-priority victims did not preempt newest first");

  config.priority_preemption_threshold = 1;
  PrefillAdder strict(config, resources(0, 0, -1), running);
  expect(strict.plan_preemption(incoming, true).empty() &&
             older->kv.kv_allocated_len == 12 &&
             newer->kv.kv_allocated_len == 12,
         "threshold tie preempted or mutated ownership");

  config.priority_preemption_threshold = 0;
  config.schedule_low_priority_values_first = true;
  incoming->priority = 0;
  PrefillAdder low_first(config, resources(0, 0, -1), running);
  expect(low_first.plan_preemption(incoming, true) ==
             std::vector<ReqPtr>{newer},
         "low-value-first preemption direction is wrong");

  older->kv.kv_allocated_len = 8;
  newer->kv.kv_allocated_len = 8;
  incoming->max_new_tokens = 4;
  incoming->priority = 3;
  config.schedule_low_priority_values_first = false;
  PrefillAdder multi(config, resources(0, 0, -1), running);
  const auto multi_victims = multi.plan_preemption(incoming, true);
  expect(multi_victims.size() == 2 &&
             older->kv.kv_allocated_len == 8 &&
             newer->kv.kv_allocated_len == 8,
         "multi-victim preemption plan was partial or non-atomic");
}

ReqPtr run_retraction_case(RetractionPolicy policy, bool low_first,
                           const ReqPtr& first, const ReqPtr& second) {
  SchedulerConfig config;
  config.prefill_decode_interval = 0;  // Explicit admission cadence.
  config.prefill.page_size = 4;
  config.prefill.max_prefill_tokens = 128;
  config.retraction_policy = policy;
  config.schedule_low_priority_values_first = low_first;
  Scheduler scheduler(config);
  const std::size_t first_decoded = first->output_ids.size();
  const std::size_t second_decoded = second->output_ids.size();
  first->output_ids.clear();
  second->output_ids.clear();
  admit_all(scheduler, {first, second});
  first->output_ids.assign(first_decoded, 1);
  second->output_ids.assign(second_decoded, 1);
  (void)scheduler.get_next_batch_to_run(resources(4));
  expect(scheduler.waiting_queue().size() == 1,
         "retraction case did not retract exactly one request");
  return scheduler.waiting_queue()[0];
}

void test_all_configured_retraction_orders() {
  auto length_keep = make_req("length-keep", 4, 100);
  auto length_drop = make_req("length-drop", 4, 100);
  length_keep->output_ids.assign(5, 1);
  length_drop->output_ids.assign(2, 1);
  expect(run_retraction_case(RetractionPolicy::kLength, false,
                             length_keep, length_drop) == length_drop,
         "length retraction did not keep more-decoded request");

  auto short_prompt = make_req("short-prompt", 4, 100);
  auto long_prompt = make_req("long-prompt", 8, 100);
  short_prompt->output_ids.assign(3, 1);
  long_prompt->output_ids.assign(3, 1);
  expect(run_retraction_case(RetractionPolicy::kLength, false,
                             short_prompt, long_prompt) == long_prompt,
         "length retraction prompt tie-break is wrong");

  auto high = make_req("high", 4, 100);
  auto low = make_req("low", 4, 100);
  high->priority = 9;
  low->priority = 1;
  expect(run_retraction_case(RetractionPolicy::kPriority, false,
                             high, low) == low,
         "high-value-first priority retraction is wrong");

  auto low_value = make_req("low-value", 4, 100);
  auto high_value = make_req("high-value", 4, 100);
  low_value->priority = 1;
  high_value->priority = 9;
  expect(run_retraction_case(RetractionPolicy::kPriority, true,
                             low_value, high_value) == high_value,
         "low-value-first priority retraction is wrong");
}

void test_inflight_length_finish_ownership() {
  for (bool all_finish : {false, true}) {
    SchedulerConfig config;
    config.max_running_requests = 2;
    config.prefill_decode_interval = 0;
    qvac_grid::RetractionHooks hooks;
    hooks.check_decode_capacity = [](std::int64_t) { return true; };
    hooks.release_req = [](const ReqPtr&, std::size_t) {
      throw std::runtime_error("no retraction expected");
    };
    Scheduler scheduler(config, {}, {}, hooks);
    auto first = make_req("first", 4, 2);
    auto second = make_req("second", 4, all_finish ? 2 : 4);
    admit_all(scheduler, {first, second});
    expect(scheduler.submit(make_req("waiting", 4, 3)), "waiting submit");
    const auto queued = require_batch(scheduler.get_next_batch_to_run(resources(2000)),
                                     ForwardMode::DECODE, "queued decode");
    expect(scheduler.running_batch().batch_is_full, "running count blocks admission");
    const auto finishing = scheduler.filter_finishing_inflight(queued);
    auto next = queued;
    next.filter_finished(finishing);
    expect(finishing.size() == (all_finish ? 2 : 1), "inflight finishing rows");
    expect(next.reqs.size() == (all_finish ? 0 : 1), "next decode excludes finishing rows");
    expect(!scheduler.running_batch().batch_is_full, "length exclusion reopens admission");
    expect(!first->finished() && first->kv.holds_kv() && queued.reqs.size() == 2,
           "filter must retain queued results and request ownership");
    expect(!scheduler.get_next_batch_to_run(resources(2000)).batch_to_run,
           "queued result still owns the in-flight batch");
    const auto output = scheduler.complete_decode(queued,
        {{.rid = "first", .token_id = 7}, {.rid = "second", .token_id = 8}});
    expect(output.events.size() == 2 && output.releases.size() == finishing.size(),
           "queued rows each emit once and only terminal rows release");
    expect(first->finished() && first->output_ids.size() == 2 && first->kv.is_released(),
           "terminal row releases after collection");
    const auto admitted = require_batch(scheduler.get_next_batch_to_run(resources(2000)),
                                       ForwardMode::EXTEND, "slot reuse");
    expect(admitted.reqs.front()->rid == "waiting", "held slot becomes reusable");
  }
  auto original = make_req("reused-id", 4, 2);
  original->output_ids = {7};
  auto replacement = make_req("reused-id", 4, 2);
  replacement->output_ids = {7};
  ScheduleBatch batch, queued;
  batch.reqs = {original, replacement};
  queued.reqs = {original};
  expect(qvac_grid::reqs_finishing_inflight(batch, queued) == std::vector<ReqPtr>{original},
         "queued membership must use request identity, not reused ids");
  expect(qvac_grid::reqs_finishing_inflight(batch, {}).empty(), "no queued result, no exclusions");
}

void test_ignore_eos_running_reservation() {
  PrefillConfig config;
  config.new_token_ratio = 0.1;
  ScheduleBatch running;
  auto req = make_req("fixed-length", 8, 100);
  req->output_ids.resize(20);
  req->ignore_eos = true;
  running.reqs.push_back(req);
  PrefillAdder fixed(config, resources(100), running);
  expect(fixed.rem_total_tokens_exact() == 20.0,
         "ignore_eos must reserve all 80 remaining tokens");
  // A new prompt that would consume the fixed request's reservation waits.
  auto incoming = make_req("incoming", 24, 1);
  expect(fixed.add_one_req(incoming) == AddReqResult::kNoToken,
         "fixed-length decode reservation must prevent over-admission");
  req->ignore_eos = false;
  PrefillAdder early_stop(config, resources(100), running);
  expect(early_stop.rem_total_tokens_exact() == 92.0,
         "ordinary requests still use the configured estimate");
  expect(early_stop.add_one_req(incoming) == AddReqResult::kContinue,
         "ordinary estimated headroom should allow the new prompt");
}

void test_new_token_ratio_tracker_decay_reset_and_min_boundaries() {
  NewTokenRatioTracker tracker(0.8, 0.2, 3);
  tracker.decay_step();
  expect(std::abs(tracker.current - 0.6) < 1e-12,
         "ratio first decay is wrong");
  tracker.decay_step();
  tracker.decay_step();
  tracker.decay_step();
  expect(std::abs(tracker.current - 0.2) < 1e-12,
         "ratio decayed below its minimum");
  tracker.reset();
  expect(std::abs(tracker.current - 0.8) < 1e-12,
         "ratio reset did not restore initial value");

  NewTokenRatioTracker clamped(2.0, 5.0, 10);
  expect(clamped.init == 1.0 && clamped.min == 1.0 &&
             clamped.current == 1.0,
         "ratio constructor did not clamp init/min boundaries");
  NewTokenRatioTracker fixed(0.7, 0.1, 0);
  fixed.decay_step();
  expect(fixed.current == 0.7,
         "zero-step ratio unexpectedly decayed");
}

void test_retraction_ratio_and_progress() {
  SchedulerConfig config;
  config.prefill_decode_interval = 0;  // Explicit admission cadence.
  config.prefill.page_size = 4;
  config.prefill.max_prefill_tokens = 128;
  config.retraction_policy = RetractionPolicy::kLength;
  config.retract_decode_steps = 2;
  Scheduler scheduler(config);
  auto keep = make_req("keep", 4, 100);
  auto retract = make_req("retract", 8, 20);
  admit_all(scheduler, {keep, retract});
  keep->output_ids.assign(5, 1);
  retract->output_ids.assign(1, 2);
  keep->sampling_offset = 11;
  retract->sampling_offset = 7;
  const auto saved_output = retract->output_ids;

  NextBatchPlan plan =
      scheduler.get_next_batch_to_run(resources(4));
  require_batch(plan, ForwardMode::DECODE, "retraction");
  expect(scheduler.waiting_queue() ==
             std::vector<ReqPtr>{retract} &&
             retract->output_ids == saved_output &&
             retract->sampling_offset == 7,
         "retraction lost emitted output or RNG progress");
  const double expected = 3.0 / 21.0;
  expect(std::abs(scheduler.new_token_ratio_tracker().current -
                  expected) < 1e-12,
         "retraction ratio did not use retracted request set");
}

void test_split_swa_retraction_waits_for_physical_release() {
  SchedulerConfig config;
  config.prefill_decode_interval = 0;  // Explicit admission cadence.
  config.prefill.page_size = 4;
  config.prefill.max_prefill_tokens = 128;
  // A hybrid sliding-window model (window 4, a 64-token SWA pool): the
  // retracted request's SWA budget (8 tokens) does not fit 4 free tokens.
  config.prefill.sliding_window_size = 4;
  config.prefill.swa_pool_tokens = 64;
  Scheduler scheduler(config);
  auto keep = make_req("swa-keep", 4, 16);
  auto release = make_req("swa-release", 4, 16);
  ResourceObservation setup = resources(2000);
  setup.available_swa_tokens = 64;
  admit_all(scheduler, {keep, release}, setup);

  ResourceObservation exhausted = resources(128);
  exhausted.available_swa_tokens = 0;
  exhausted.evictable_swa_tokens = 0;
  const NextBatchPlan release_only =
      scheduler.get_next_batch_to_run(exhausted);
  expect(!release_only.batch_to_run && release_only.releases.size() == 1 &&
             release_only.output.events.empty() &&
             scheduler.running_batch().reqs.size() == 1 &&
             scheduler.waiting_queue().size() == 1,
         "split SWA retraction used logical FULL ownership as free SWA");

  ResourceObservation released = exhausted;
  released.available_swa_tokens = 4;
  require_batch(scheduler.get_next_batch_to_run(released),
                ForwardMode::DECODE,
                "split SWA physical release retry");
}

// get_next_batch_to_run filters finished rows before prefill admission.
void test_finished_decode_preserves_prefill_admission_order() {
  SchedulerConfig config;
  config.prefill_decode_interval = 0;  // Explicit admission cadence.
  config.prefill.page_size = 4;
  config.prefill.max_prefill_tokens = 128;
  config.max_running_requests = 2;
  Scheduler scheduler(config);
  auto short_req = make_req("short", 4, 2);
  auto long_req = make_req("long", 4, 16);
  auto waiting = make_req("waiting", 4, 8);
  admit_all(scheduler, {short_req, long_req});
  expect(scheduler.submit(waiting), "could not enqueue admission-order request");
  const auto first = require_batch(scheduler.get_next_batch_to_run(resources(2000)),
                                   ForwardMode::DECODE,
                                   "full batch before finish");
  (void)scheduler.complete_decode(first, {{short_req->rid, 101, std::nullopt},
                                         {long_req->rid, 102, std::nullopt}});
  expect(short_req->finished(), "short request did not finish");
  const auto next = require_batch(scheduler.get_next_batch_to_run(resources(2000)),
                                  ForwardMode::EXTEND,
                                  "admit after filtering round");
  expect(next.reqs == std::vector<ReqPtr>{waiting},
         "waiting request did not resume after filtering");
}

void test_mixed_prefill_filters_finished_decode_rows() {
  SchedulerConfig config;
  config.prefill_decode_interval = 0;  // Explicit admission cadence.
  config.prefill.page_size = 4;
  config.prefill.max_prefill_tokens = 128;
  config.enable_mixed_prefill_decode = true;
  Scheduler scheduler(config);
  auto short_req = make_req("mixed-short", 4, 2);
  auto long_req = make_req("mixed-long", 4, 16);
  admit_all(scheduler, {short_req, long_req});
  const auto decode = require_batch(scheduler.get_next_batch_to_run(resources(2000)),
                                    ForwardMode::DECODE, "mixed setup");
  (void)scheduler.complete_decode(decode, {{short_req->rid, 101, std::nullopt},
                                          {long_req->rid, 102, std::nullopt}});
  auto waiting = make_req("mixed-new", 4, 8);
  expect(scheduler.submit(waiting), "could not enqueue mixed request");
  const auto mixed = require_batch(scheduler.get_next_batch_to_run(resources(2000)),
                                   ForwardMode::MIXED,
                                   "mixed after decode finish");
  expect(mixed.reqs == std::vector<ReqPtr>{waiting, long_req},
         "mixed prefill reused a finished decode row");
}

void test_swa_admission_retries_after_window_eviction() {
  SchedulerConfig config;
  config.prefill_decode_interval = 0;  // Explicit admission cadence.
  config.prefill.page_size = 4;
  config.prefill.max_prefill_tokens = 128;
  config.prefill.sliding_window_size = 4;
  config.prefill.swa_pool_tokens = 64;
  Scheduler scheduler(config);
  auto running = make_req("swa-running", 8, 16);
  auto waiting = make_req("swa-waiting", 16, 16);
  auto available = resources(2000);
  available.available_swa_tokens = 64;
  admit_all(scheduler, {running}, available);
  expect(scheduler.submit(waiting), "could not enqueue SWA request");
  auto pressure = available;
  pressure.available_swa_tokens = 8;
  const auto decode = require_batch(scheduler.get_next_batch_to_run(pressure),
                                   ForwardMode::DECODE,
                                   "SWA pressure decode");
  expect(scheduler.running_batch().batch_is_full,
         "SWA pressure did not mark the batch full");
  (void)scheduler.complete_decode(decode, {{running->rid, 101, std::nullopt}});
  // Decode evicts the old window; no request has finished. Prefill admission
  // is retried on every SWA pass instead of waiting for completion.
  const auto resumed = require_batch(scheduler.get_next_batch_to_run(available),
                                    ForwardMode::EXTEND,
                                    "SWA capacity returned");
  expect(resumed.reqs.size() == 1 && resumed.reqs.front() == waiting &&
             !running->finished(),
         "SWA admission waited for a running request to finish");
}

void test_abort_idempotence() {
  SchedulerConfig config;
  config.prefill_decode_interval = 0;  // Explicit admission cadence.
  config.prefill.page_size = 4;
  Scheduler scheduler(config);
  auto req = make_req("abort", 4, 2);
  expect(scheduler.submit(req), "abort submit failed");
  expect(scheduler.abort_request("abort").output.events.size() == 1,
         "first abort did not emit");
  expect(scheduler.abort_request("abort").output.empty(),
         "abort was not idempotent");
}

void test_upstream_request_timeouts() {
  using namespace std::chrono_literals;

  SchedulerConfig waiting_config;
  waiting_config.prefill_decode_interval = 0;  // Explicit admission cadence.
  waiting_config.prefill.page_size = 4;
  waiting_config.max_running_requests = 1;
  waiting_config.request_waiting_timeout = 10s;
  Scheduler waiting_scheduler(waiting_config);
  auto running = make_req("timeout-running-holder", 4, 8);
  admit_all(waiting_scheduler, {running});
  auto waiting = make_req("timeout-waiting", 4, 8);
  expect(waiting_scheduler.submit(waiting), "waiting timeout submit failed");
  waiting->wait_queue_entry_time = Req::Clock::now() - 11s;
  const NextBatchPlan waiting_plan =
      waiting_scheduler.get_next_batch_to_run(resources(100));
  expect(waiting_plan.output.events.size() == 1 &&
             waiting_plan.output.events.front().rid == waiting->rid &&
             waiting_plan.output.events.front().finished_reason &&
             waiting_plan.output.events.front().finished_reason->kind ==
                 qvac_grid::FinishReason::Kind::kAbort &&
             waiting_plan.output.events.front().finished_reason->message ==
                 "Request waiting timeout reached." &&
             waiting_scheduler.waiting_queue().empty(),
         "waiting timeout did not match upstream abort semantics");

  SchedulerConfig running_config;
  running_config.prefill_decode_interval = 0;  // Explicit admission cadence.
  running_config.prefill.page_size = 4;
  running_config.request_running_timeout = 10s;
  Scheduler running_scheduler(running_config);
  auto request = make_req("timeout-running", 4, 8);
  admit_all(running_scheduler, {request});
  request->forward_entry_time = Req::Clock::now() - 11s;
  const NextBatchPlan running_plan =
      running_scheduler.get_next_batch_to_run(resources(100));
  expect(running_plan.output.events.size() == 1 &&
             running_plan.output.events.front().rid == request->rid &&
             running_plan.output.events.front().finished_reason &&
             running_plan.output.events.front().finished_reason->kind ==
                 qvac_grid::FinishReason::Kind::kAbort &&
             running_plan.output.events.front().finished_reason->message ==
                 "Request running timeout reached." &&
             running_plan.releases.size() == 1 &&
             running_scheduler.running_batch().empty() &&
             !running_plan.batch_to_run,
         "running timeout did not match upstream abort semantics");
}

// The timeout poll emits aborts only; rank 0 broadcasts them and every rank
// applies them through abort_request with the timeout message, immediately
// or once the in-flight batch completes.
void test_polled_timeout_aborts() {
  using namespace std::chrono_literals;
  using qvac_grid::TimeoutAbort;

  SchedulerConfig config;
  config.prefill_decode_interval = 0;  // Explicit admission cadence.
  config.prefill.page_size = 4;
  config.max_running_requests = 1;
  config.request_waiting_timeout = 10s;
  config.request_running_timeout = 10s;
  config.abort_timeouts_in_scheduler = false;
  Scheduler scheduler(config);
  auto running = make_req("polled-running", 4, 8);
  admit_all(scheduler, {running});
  auto waiting = make_req("polled-waiting", 4, 8);
  expect(scheduler.submit(waiting), "polled timeout submit failed");
  const auto now = Req::Clock::now();
  waiting->wait_queue_entry_time = now - 11s;
  running->forward_entry_time = now - 11s;
  const std::vector<TimeoutAbort> expected{
      {"polled-waiting", "Request waiting timeout reached."},
      {"polled-running", "Request running timeout reached."}};
  expect(scheduler.poll_timeout_aborts(now) == expected,
         "polled timeouts differ from upstream's");
  expect(scheduler.poll_timeout_aborts(now - 2s).empty(),
         "an unexpired request was polled");

  // Scheduling leaves expired requests to the polled aborts.
  ScheduleBatch decode = require_batch(
      scheduler.get_next_batch_to_run(resources(100)),
      ForwardMode::DECODE, "polled timeout decode");
  expect(scheduler.waiting_queue().size() == 1 &&
             decode.reqs == std::vector<ReqPtr>{running},
         "scheduling aborted an expired request itself");

  const NextBatchPlan waiting_abort = scheduler.abort_request(
      waiting->rid, false, true, expected[0].message);
  expect(waiting_abort.output.events.size() == 1 &&
             waiting_abort.output.events[0].finished_reason &&
             waiting_abort.output.events[0].finished_reason->kind ==
                 qvac_grid::FinishReason::Kind::kAbort &&
             waiting_abort.output.events[0].finished_reason->message ==
                 expected[0].message &&
             scheduler.waiting_queue().empty(),
         "waiting timeout abort lost its message");

  const NextBatchPlan running_abort = scheduler.abort_request(
      running->rid, false, true, expected[1].message);
  expect(running_abort.output.empty() && running->abort_pending,
         "running timeout abort did not wait for the in-flight batch");
  const auto completed =
      scheduler.complete_decode(
          decode, {DecodeResult{.rid = running->rid, .token_id = 999}});
  expect(completed.events.size() == 1 &&
             completed.events[0].finished_reason &&
             completed.events[0].finished_reason->message ==
                 expected[1].message &&
             running->kv.is_released(),
         "deferred timeout abort lost its message");
}

void test_deferred_chunk_abort_race() {
  SchedulerConfig config;
  config.prefill_decode_interval = 0;  // Explicit admission cadence.
  config.prefill.page_size = 4;
  config.prefill.max_prefill_tokens = 64;
  config.prefill.chunked_prefill_size = 4;
  Scheduler scheduler(config);
  auto req = make_req("middle-abort", 8, 4);
  expect(scheduler.submit(req), "middle abort submit failed");
  ScheduleBatch middle = require_batch(
      scheduler.get_next_batch_to_run(resources(100)),
      ForwardMode::EXTEND, "middle abort batch");
  const ExtendRange executing = *req->extend_range;

  NextBatchPlan pending = scheduler.abort_request(req->rid);
  expect(pending.output.empty() && pending.releases.empty() &&
             req->abort_pending && scheduler.inflight_batch() &&
             scheduler.inflight_batch()->reqs ==
                 std::vector<ReqPtr>{req} &&
             req->extend_range &&
             req->extend_range->begin == executing.begin &&
             req->extend_range->end == executing.end,
         "abort invalidated an executing middle-chunk row");
  expect(scheduler.abort_request(req->rid).output.empty(),
         "repeated pending abort emitted early");

  const auto completed = scheduler.complete_prefill(middle, {});
  expect(completed.events.size() == 1 &&
             completed.events[0].finished_reason &&
             completed.events[0].finished_reason->kind ==
                 qvac_grid::FinishReason::Kind::kAbort &&
             completed.releases.size() == 1 &&
             !req->abort_pending && req->kv.is_released() &&
             !scheduler.chunked_req(),
         "middle abort was not finalized exactly once on completion");
  expect(scheduler.abort_request(req->rid).output.empty(),
         "completed abort was not idempotent");
}

void test_abort_waiting_retained_inflight_decode_and_finished_races() {
  SchedulerConfig chunk_config;
  chunk_config.prefill_decode_interval = 0;  // Explicit admission cadence.
  chunk_config.prefill.page_size = 4;
  chunk_config.prefill.max_prefill_tokens = 64;
  chunk_config.prefill.chunked_prefill_size = 4;

  Scheduler waiting_scheduler(chunk_config);
  auto waiting = make_req("waiting-abort", 4);
  expect(waiting_scheduler.submit(waiting), "waiting abort submit failed");
  const auto waiting_abort = waiting_scheduler.abort_request(waiting->rid);
  expect(waiting_abort.output.events.size() == 1 &&
             waiting_abort.releases.empty(),
         "waiting abort release/output semantics are wrong");

  Scheduler retained_scheduler(chunk_config);
  auto retained = make_req("retained-abort", 8);
  expect(retained_scheduler.submit(retained), "retained abort submit failed");
  ScheduleBatch middle = require_batch(
      retained_scheduler.get_next_batch_to_run(resources(100)),
      ForwardMode::EXTEND, "retained setup");
  (void)retained_scheduler.complete_prefill(middle, {});
  const auto retained_abort =
      retained_scheduler.abort_request(retained->rid);
  expect(retained_abort.output.events.size() == 1 &&
             retained_abort.releases.size() == 1 &&
             !retained_scheduler.chunked_req(),
         "retained chunk abort did not release immediately");

  SchedulerConfig decode_config;
  decode_config.prefill_decode_interval = 0;  // Explicit admission cadence.
  decode_config.prefill.page_size = 4;
  Scheduler decode_scheduler(decode_config);
  auto decoding = make_req("decode-abort", 4, 8);
  admit_all(decode_scheduler, {decoding});
  const auto output_before = decoding->output_ids;
  ScheduleBatch decode = require_batch(
      decode_scheduler.get_next_batch_to_run(resources(100)),
      ForwardMode::DECODE, "decode abort batch");
  expect(decode_scheduler.abort_request(decoding->rid).output.empty(),
         "in-flight decode abort emitted early");
  const auto decode_abort = decode_scheduler.complete_decode(
      decode, {DecodeResult{.rid = decoding->rid, .token_id = 999}});
  expect(decode_abort.events.size() == 1 &&
             decode_abort.releases.size() == 1 &&
             decoding->output_ids == output_before,
         "decode abort consumed or emitted the drained model token");

  Scheduler finished_scheduler(decode_config);
  auto finished = make_req("finished-abort", 4, 1);
  admit_all(finished_scheduler, {finished});
  expect(finished->finished() &&
             finished_scheduler.abort_request(finished->rid).output.empty(),
         "abort overrode an already-finished request");
}

// RetractionHooks, the prefix cache's side of check_decode_capacity and
// release_req as SchedulerLoop binds it: a decode round calls them in
// retract_decode's order. The fake cache frees one page per released request.
void test_hooked_retraction_follows_upstream() {
  SchedulerConfig config;
  config.prefill_decode_interval = 0;  // Explicit admission cadence.
  config.prefill.page_size = 4;
  config.prefill.max_prefill_tokens = 128;
  config.retract_decode_steps = 20;
  std::vector<std::string> calls;
  std::int64_t available = 4;
  qvac_grid::RetractionHooks hooks;
  hooks.check_decode_capacity = [&](std::int64_t num_tokens) {
    calls.push_back("check " + std::to_string(num_tokens));
    return available >= num_tokens;
  };
  hooks.release_req = [&](const ReqPtr& req, std::size_t remaining) {
    calls.push_back("release " + req->rid + " " + std::to_string(remaining));
    available += 4;
  };

  // Three requests at a page boundary need a page each; one page is free.
  Scheduler scheduler(config, {}, {}, hooks);
  auto longest = make_req("longest", 4, 50);
  auto long_prompt = make_req("long-prompt", 8, 50);
  auto short_prompt = make_req("short-prompt", 4, 50);
  admit_all(scheduler, {longest, long_prompt, short_prompt});
  longest->output_ids.assign(3, 1);
  NextBatchPlan plan = scheduler.get_next_batch_to_run(resources(1000));
  const ScheduleBatch decode =
      require_batch(plan, ForwardMode::DECODE, "hooked retraction");
  // check_decode_mem for all, retract the least preferred (shortest output,
  // then longest prompt) with release_req(remaining 2), check again.
  expect(calls == std::vector<std::string>{"check 12", "release long-prompt 2", "check 8"},
         "hooked retraction did not follow update_running_batch / retract_decode");
  // filter_batch(keep_indices): the kept requests in retraction order.
  expect(decode.reqs == std::vector<ReqPtr>{longest, short_prompt} &&
             scheduler.running_batch().reqs == decode.reqs &&
             scheduler.waiting_queue() == std::vector<ReqPtr>{long_prompt} &&
             plan.releases.size() == 1 && plan.releases[0].rid == "long-prompt" &&
             !plan.releases[0].insert && long_prompt->kv.is_released(),
         "hooked retraction kept, requeued or released the wrong requests");
  expect(long_prompt->retraction_count == 1 && longest->retraction_count == 0 &&
             short_prompt->retraction_count == 0, "retraction count is not per request");
  // estimate_new_token_ratio_after_retract over the kept requests.
  expect(std::abs(scheduler.new_token_ratio_tracker().current - 44.0 / 101.0) < 1e-12,
         "hooked retraction ratio did not use the kept requests");

  // The step fits: one check, no retraction.
  calls.clear();
  available = 1000;
  Scheduler fits(config, {}, {}, hooks);
  auto fitting = make_req("fitting", 4, 50);
  admit_all(fits, {fitting});
  require_batch(fits.get_next_batch_to_run(resources(1000)), ForwardMode::DECODE,
                "hooked retraction fits");
  expect(calls == std::vector<std::string>{"check 4"}, "a fitting step retracted");

  // Even the last request does not fit: it is aborted and released.
  calls.clear();
  available = 0;
  hooks.release_req = [&](const ReqPtr& req, std::size_t remaining) {
    calls.push_back("release " + req->rid + " " + std::to_string(remaining));
  };
  Scheduler last(config, {}, {}, hooks);
  auto solo = make_req("solo", 4, 50);
  admit_all(last, {solo});
  const NextBatchPlan aborted = last.get_next_batch_to_run(resources(1000));
  expect(calls == std::vector<std::string>{"check 4", "check 4", "release solo 0"} &&
             !aborted.batch_to_run && aborted.releases.size() == 1 &&
             aborted.output.events.size() == 1 && solo->finished() &&
             solo->finished_reason->kind ==
                 qvac_grid::FinishReason::Kind::kResourceExhausted &&
             last.running_batch().reqs.empty() && solo->retraction_count == 1,
         "the last request that cannot fit was not aborted as upstream's");
}

// Priority preemption releases each victim through release_req in running-batch
// order.
void test_hooked_preemption_releases_through_release_req() {
  SchedulerConfig config;
  config.prefill_decode_interval = 0;  // Explicit admission cadence.
  config.prefill.page_size = 4;
  config.prefill.max_prefill_tokens = 64;
  config.prefill.priority_preemption_threshold = 1;
  config.enable_priority_preemption = true;
  config.max_running_requests = 1;
  std::vector<std::string> calls;
  qvac_grid::RetractionHooks hooks;
  hooks.check_decode_capacity = [](std::int64_t) { return true; };
  hooks.release_req = [&](const ReqPtr& req, std::size_t remaining) {
    calls.push_back("release " + req->rid + " " + std::to_string(remaining));
  };
  Scheduler scheduler(config, {}, {}, hooks);
  auto victim = make_req("victim", 4, 100);
  victim->priority = 0;
  admit_all(scheduler, {victim});
  auto incoming = make_req("incoming", 4, 10);
  incoming->priority = 2;
  expect(scheduler.submit(incoming), "hooked preemption submit failed");
  const NextBatchPlan plan =
      scheduler.get_next_batch_to_run(resources(100, 0, -1));
  require_batch(plan, ForwardMode::EXTEND, "hooked preemption");
  expect(calls == std::vector<std::string>{"release victim 0"} &&
             plan.releases.size() == 1 && !plan.releases[0].insert,
         "preemption did not release its victim through release_req");
}

// Aborting a running request (to_finish): it rides its next step
// and is released with that step's result, inserting its KV; a middle
// chunk's abort releases without inserting.
void test_running_abort_rides_next_step_and_inserts() {
  SchedulerConfig config;
  config.prefill_decode_interval = 0;  // Explicit admission cadence.
  config.prefill.page_size = 4;
  Scheduler scheduler(config);
  auto req = make_req("running-abort", 4, 8);
  admit_all(scheduler, {req});
  const auto output_before = req->output_ids;
  const NextBatchPlan deferred =
      scheduler.abort_request(req->rid);
  expect(deferred.output.empty() && deferred.releases.empty() && req->abort_pending,
         "a running request's abort did not wait for its next step");
  const ScheduleBatch decode = require_batch(
      scheduler.get_next_batch_to_run(resources(100)), ForwardMode::DECODE,
      "running abort step");
  expect(decode.reqs == std::vector<ReqPtr>{req}, "the aborted request did not ride its step");
  const auto done = scheduler.complete_decode(
      decode, {DecodeResult{.rid = req->rid, .token_id = 7}});
  expect(done.events.size() == 1 && done.events[0].finished_reason &&
             done.events[0].finished_reason->kind == qvac_grid::FinishReason::Kind::kAbort &&
             done.releases.size() == 1 && done.releases[0].insert &&
             req->output_ids == output_before,
         "a running abort was not released with its step's result, inserting");

  // A request whose final prefill chunk is in flight inserts; a middle
  // chunk's abort does not.
  SchedulerConfig chunk_config;
  chunk_config.prefill_decode_interval = 0;  // Explicit admission cadence.
  chunk_config.prefill.page_size = 4;
  chunk_config.prefill.max_prefill_tokens = 64;
  chunk_config.prefill.chunked_prefill_size = 4;
  Scheduler chunked(chunk_config);
  auto middle = make_req("middle-insert", 8, 4);
  expect(chunked.submit(middle), "middle abort submit failed");
  ScheduleBatch first = require_batch(chunked.get_next_batch_to_run(resources(100)),
                                       ForwardMode::EXTEND, "middle chunk");
  (void)chunked.abort_request(middle->rid);
  const auto middle_done = chunked.complete_prefill(first, {});
  expect(middle_done.releases.size() == 1 && !middle_done.releases[0].insert,
         "a middle chunk's abort inserted");

  Scheduler finals(chunk_config);
  auto final_req = make_req("final-insert", 8, 4);
  expect(finals.submit(final_req), "final abort submit failed");
  ScheduleBatch head = require_batch(finals.get_next_batch_to_run(resources(100)),
                                      ForwardMode::EXTEND, "first chunk");
  (void)finals.complete_prefill(head, {});
  ScheduleBatch tail = require_batch(finals.get_next_batch_to_run(resources(100)),
                                      ForwardMode::EXTEND, "final chunk");
  (void)finals.abort_request(final_req->rid);
  const auto final_done = finals.complete_prefill(tail, final_results(tail));
  expect(final_done.releases.size() == 1 && final_done.releases[0].insert,
         "an abort with its final chunk in flight did not insert");
}

void test_many_chunked_requests_retract_and_finish_exactly() {
  SchedulerConfig config;
  config.prefill_decode_interval = 0;  // Explicit admission cadence.
  config.prefill.page_size = 4;
  config.prefill.max_prefill_tokens = 32;
  config.prefill.chunked_prefill_size = 8;
  config.enable_mixed_prefill_decode = false;
  config.max_running_requests = 5;
  Scheduler scheduler(config);

  std::vector<ReqPtr> reqs;
  for (int index = 0; index < 5; ++index) {
    ReqPtr request = make_req("many-" + std::to_string(index), 20, 20);
    expect(scheduler.submit(request), "many-request submit failed");
    reqs.push_back(std::move(request));
  }

  bool forced_retraction = false;
  std::size_t max_batch_size = 0;
  std::size_t emitted_tokens = 0;
  for (int step = 0; step < 512; ++step) {
    ResourceObservation observation = resources(10000, 5, -1);
    if (!forced_retraction && scheduler.waiting_queue().empty() &&
        scheduler.running_batch().reqs.size() >= 5 &&
        scheduler.running_batch().new_tokens_required_next_decode(4) > 4) {
      observation.available_kv_tokens = 4;
      forced_retraction = true;
    }
    NextBatchPlan plan = scheduler.get_next_batch_to_run(observation);
    if (!plan.batch_to_run) {
      const bool all_finished =
          std::all_of(reqs.begin(), reqs.end(),
                      [](const ReqPtr &request) { return request->finished(); });
      if (all_finished)
        break;
      continue;
    }

    const ScheduleBatch batch = *plan.batch_to_run;
    max_batch_size = std::max(max_batch_size, batch.reqs.size());
    std::vector<PrefillResult> prefill;
    std::vector<DecodeResult> decode;
    for (std::size_t row = 0; row < batch.reqs.size(); ++row) {
      const ReqPtr &request = batch.reqs[row];
      if (row < batch.num_prefill_reqs) {
        if (request->extend_range &&
            request->extend_range->end >= request->sequence_length()) {
          prefill.push_back(
              {.rid = request->rid, .token_id = 9419});
        }
      } else {
        decode.push_back({.rid = request->rid, .token_id = 9419});
      }
    }

    qvac_grid::SchedulerOutputBatch output;
    if (batch.forward_mode == ForwardMode::EXTEND) {
      output = scheduler.complete_prefill(batch, prefill);
    } else if (batch.forward_mode == ForwardMode::MIXED) {
      output = scheduler.complete_mixed(batch, prefill, decode);
    } else {
      output = scheduler.complete_decode(batch, decode);
    }
    for (const auto &event : output.events)
      emitted_tokens += event.token_ids.size();
  }

  expect(forced_retraction && max_batch_size > 4,
         "many-request regression did not stagger and retract a wide batch: " +
             std::to_string(forced_retraction) + "," +
             std::to_string(max_batch_size));
  expect(std::any_of(reqs.begin(), reqs.end(),
                     [](const ReqPtr &request) {
                       return request->retracted_stain;
                     }),
         "many-request regression did not exercise re-admission");
  expect(emitted_tokens == reqs.size() * 20,
         "many-request regression emitted the wrong aggregate token count");
  for (const ReqPtr &request : reqs) {
    expect(request->output_ids ==
               std::vector<std::int64_t>(20, 9419) &&
               request->finished_reason &&
               request->finished_reason->kind ==
                   qvac_grid::FinishReason::Kind::kLength &&
               request->kv.is_released(),
           "chunked retracted request did not finish exactly at max_new_tokens");
  }
}

}  // namespace

void test_retracted_decode_keeps_tokens_and_requeues() {
  SchedulerConfig config;
  config.prefill_decode_interval = 0;  // Explicit admission cadence.
  config.prefill.page_size = 1;
  config.prefill.max_prefill_tokens = 64;
  config.prefill.chunked_prefill_size = 64;
  Scheduler scheduler(config);
  auto req = make_req("retract", 4, 8);
  expect(scheduler.submit(req), "retract submit failed");
  ScheduleBatch prefill = require_batch(
      scheduler.get_next_batch_to_run(resources(1000)),
      ForwardMode::EXTEND, "retract prefill");
  (void)scheduler.complete_prefill(prefill, final_results(prefill, 7));
  const auto committed = req->kv.kv_committed_len;
  const auto outputs = req->output_ids.size();
  ScheduleBatch decode = require_batch(
      scheduler.get_next_batch_to_run(resources(1000)),
      ForwardMode::DECODE, "retract decode");
  const DecodeResult retracted{
      .rid = req->rid,
      .rng_advance = 0,
      .retracted = true,
  };
  const auto output = scheduler.complete_decode(decode, {retracted});
  expect(output.events.empty(), "retracted decode emitted tokens");
  expect(req->kv.is_released() && req->kv.kv_committed_len == 0 &&
             committed > 0,
         "retracted decode kept its KV reservation");
  expect(req->output_ids.size() == outputs,
         "retracted decode appended tokens");
  expect(scheduler.running_batch().reqs.empty(),
         "retracted request stayed running");
  expect(!scheduler.waiting_queue().empty() &&
             scheduler.waiting_queue().front()->rid == req->rid,
         "retracted request was not requeued");
  expect(!req->finished(), "retracted request was finished");
}

void test_decode_only_scope_never_admits() {
  SchedulerConfig config;
  config.prefill_decode_interval = 0;  // Explicit admission cadence.
  config.prefill.page_size = 1;
  config.prefill.max_prefill_tokens = 64;
  config.prefill.chunked_prefill_size = 64;
  config.max_running_requests = 2;
  Scheduler scheduler(config);
  auto running = make_req("decode-only-running", 4, 8);
  admit_all(scheduler, {running});
  auto waiting = make_req("decode-only-waiting", 4, 8);
  expect(scheduler.submit(waiting), "decode-only submit failed");

  // A free slot and KV for the waiting request: kDecodeOnly still plans only
  // the running decode (batch N + 1 is planned before admitting).
  ScheduleBatch decode = require_batch(
      scheduler.get_next_batch_to_run(resources(1000),
                                      qvac_grid::PlanScope::kDecodeOnly),
      ForwardMode::DECODE, "decode-only plan");
  expect(decode.reqs.size() == 1 && decode.reqs.front()->rid == running->rid,
         "decode-only plan changed the running rows");
  expect(scheduler.waiting_queue().size() == 1 &&
             scheduler.waiting_queue().front()->rid == waiting->rid,
         "decode-only plan admitted a waiting request");
  const DecodeResult token{.rid = running->rid, .token_id = 9};
  (void)scheduler.complete_decode(decode, {token});

  // The full scope admits it.
  ScheduleBatch prefill = require_batch(
      scheduler.get_next_batch_to_run(resources(1000)),
      ForwardMode::EXTEND, "full-scope plan after decode-only");
  expect(prefill.reqs.size() == 1 && prefill.reqs.front()->rid == waiting->rid,
         "full-scope plan did not admit the waiting request");
}

void test_launched_decode_does_not_check_capacity_again() {
  SchedulerConfig config;
  config.prefill.page_size = 1;
  config.prefill.max_prefill_tokens = 64;
  config.prefill.chunked_prefill_size = 64;
  int capacity_checks = 0;
  bool has_free_page = true;
  Scheduler scheduler(config, {}, {}, {
      .check_decode_capacity = [&](std::int64_t tokens) {
        expect(tokens == 1, "ordinary decode needs one page");
        ++capacity_checks;
        return has_free_page;
      },
      .release_req = [](const ReqPtr&, std::size_t) {},
  });
  auto req = make_req("launched", 4, 8);
  admit_all(scheduler, {req});
  const DecodeResult token{.rid = req->rid, .token_id = 9};
  const auto first = require_batch(
      scheduler.get_next_batch_to_run(resources(1)), ForwardMode::DECODE,
      "first decode");
  (void)scheduler.complete_decode(first, {token});
  expect(capacity_checks == 1, "first decode skipped the capacity check");
  has_free_page = false;
  const auto launched = require_batch(
      scheduler.get_next_batch_to_run(resources(0), qvac_grid::PlanScope::kLaunchedDecode),
      ForwardMode::DECODE, "already launched decode");
  expect(capacity_checks == 1, "already launched decode checked capacity again");
  expect(launched.reqs == std::vector<ReqPtr>{req} &&
             launched.reservations.size() == 1 &&
             launched.reservations.front().actual_kv_tokens == 1,
         "already launched decode lost the allocated page");
  (void)scheduler.complete_decode(launched, {token});
  expect(req->kv.kv_allocated_len == 6, "completion did not account for the page");
  const auto next = scheduler.get_next_batch_to_run(resources(0));
  expect(capacity_checks > 1 && !next.batch_to_run && req->finished(),
         "unlaunched decode skipped capacity checking and retraction");
}

// request_timeout_from_environment reads the SGLANG_REQ_*_TIMEOUT variables:
// seconds, disabled when unset or not positive, rejected when not a number.
void test_request_timeout_from_environment() {
  constexpr const char* kName = "SGLANG_REQ_WAITING_TIMEOUT";
  ::setenv(kName, "2.5", 1);
  expect(qvac_grid::request_timeout_from_environment(kName).count() == 2.5,
         "timeout in seconds");
  ::setenv(kName, "-1", 1);
  expect(qvac_grid::request_timeout_from_environment(kName).count() == 0.0,
         "negative timeout disables");
  ::setenv(kName, "soon", 1);
  bool rejected = false;
  try {
    (void)qvac_grid::request_timeout_from_environment(kName);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  expect(rejected, "non-numeric timeout rejected");
  ::unsetenv(kName);
  expect(qvac_grid::request_timeout_from_environment(kName).count() == 0.0,
         "unset timeout disables");
}


void test_prefill_decode_interval() {
  for (const std::int64_t requested : {-1, 0, 1, 2}) {
    SchedulerConfig config;
    expect(config.prefill_decode_interval == 0, "upstream cadence default changed");
    const std::int64_t interval = requested < 0 ? 0 : requested;
    config.prefill.page_size = 1;
    config.prefill.max_prefill_tokens = 64;
    config.prefill.chunked_prefill_size = 64;
    // Negative here means omitted: exercise the actual default, plus
    // explicit zero and positive overrides.
    if (requested >= 0)
      config.prefill_decode_interval = requested;
    Scheduler scheduler(config);
    auto running = make_req("running", 4, 16);
    admit_all(scheduler, {running});
    expect(scheduler.prefill_deferred() == (interval > 0), "interval overlap eligibility");
    expect(scheduler.submit(make_req("waiting", 4, 16)), "interval submit");
    for (std::int64_t round = 0; round < interval; ++round) {
      auto decode = require_batch(
          scheduler.get_next_batch_to_run(
              resources(2000), round == 1 ? qvac_grid::PlanScope::kDecodeOnly
                                        : qvac_grid::PlanScope::kAll),
          ForwardMode::DECODE, "interval decode");
      expect(decode.reqs.size() == 1 && decode.reqs.front() == running,
             "interval admitted queued prefill");
      expect(scheduler.prefill_deferred() == (round + 1 < interval),
             "overlap eligibility did not track remaining rounds");
      // Looking again while the batch is in flight cannot consume a round.
      expect(!scheduler.get_next_batch_to_run(resources(2000)).batch_to_run,
             "interval duplicated an in-flight batch");
      (void)scheduler.complete_decode(
          decode, {DecodeResult{.rid = running->rid, .token_id = 9}});
    }
    auto prefill = require_batch(scheduler.get_next_batch_to_run(resources(2000)),
                                ForwardMode::EXTEND, "interval expired");
    expect(prefill.reqs.size() == 1 && prefill.reqs.front()->rid == "waiting",
           "interval did not resume queued prefill");
    (void)scheduler.complete_prefill(prefill, final_results(prefill));
    expect(scheduler.submit(make_req("third", 4, 16)), "interval third submit");
    for (std::int64_t round = 0; round < interval; ++round) {
      auto decode = require_batch(scheduler.get_next_batch_to_run(resources(2000)),
                                  ForwardMode::DECODE, "rearmed interval");
      expect(decode.reqs.size() == 2, "rearmed interval lost running rows");
      (void)scheduler.complete_decode(decode,
          {DecodeResult{.rid = "running", .token_id = 10},
           DecodeResult{.rid = "waiting", .token_id = 11}});
    }
    auto next = require_batch(scheduler.get_next_batch_to_run(resources(2000)),
                             ForwardMode::EXTEND, "rearmed interval expired");
    expect(next.reqs.front()->rid == "third", "rearmed interval did not expire");
  }

  // A lone chunk cannot decode. The interval is still consumed as idle
  // rounds, then chunking resumes rather than waiting for a decode forever.
  SchedulerConfig config;
  config.prefill.page_size = 1;
  config.prefill.max_prefill_tokens = 4;
  config.prefill.chunked_prefill_size = 4;
  config.prefill_decode_interval = 2;
  Scheduler scheduler(config);
  expect(scheduler.submit(make_req("chunked", 12, 1)), "interval chunk submit");
  for (int chunk = 0; chunk < 3; ++chunk) {
    auto prefill = require_batch(scheduler.get_next_batch_to_run(resources(2000)),
                                ForwardMode::EXTEND, "interval chunk");
    expect(prefill.prefix_lens.front() == chunk * 4, "interval lost chunk position");
    (void)scheduler.complete_prefill(prefill, final_results(prefill));
    for (int idle = 0; idle < 2; ++idle)
      expect(!scheduler.get_next_batch_to_run(resources(2000)).batch_to_run,
             "interval failed to defer a chunk without runnable decode");
  }
  // A mixed prefill/decode batch also rearms the interval.
  config.prefill.max_prefill_tokens = 64;
  config.prefill.chunked_prefill_size = 64;
  config.prefill_decode_interval = 1;
  config.enable_mixed_prefill_decode = true;
  Scheduler mixed_scheduler(config);
  admit_all(mixed_scheduler, {make_req("mixed-running", 4, 16)});
  auto decode = require_batch(mixed_scheduler.get_next_batch_to_run(resources(2000)),
                              ForwardMode::DECODE, "initial mixed interval");
  (void)mixed_scheduler.complete_decode(
      decode, {DecodeResult{.rid = "mixed-running", .token_id = 9}});
  expect(mixed_scheduler.submit(make_req("mixed-incoming", 4, 16)), "mixed submit");
  auto mixed = require_batch(mixed_scheduler.get_next_batch_to_run(resources(2000)),
                             ForwardMode::MIXED, "interval mixed prefill");
  (void)mixed_scheduler.complete_mixed(
      mixed, {PrefillResult{.rid = "mixed-incoming", .token_id = 10}},
      {DecodeResult{.rid = "mixed-running", .token_id = 11}});
  expect(mixed_scheduler.submit(make_req("mixed-waiting", 4, 16)), "mixed queued submit");
  auto after_mixed = require_batch(
      mixed_scheduler.get_next_batch_to_run(resources(2000)),
      ForwardMode::DECODE, "mixed must rearm interval");
  expect(after_mixed.reqs.size() == 2, "mixed interval admitted queued prefill");

  config.prefill_decode_interval = -1;
  bool rejected = false;
  try { Scheduler invalid(config); }
  catch (const std::invalid_argument &) { rejected = true; }
  expect(rejected, "scheduler accepted a negative prefill-decode interval");
}

// The prefill delayer under the prefill gate: one gather before every gate
// call, a rank its peers cannot join waits, and a mid-chunk rank prefills
// whatever the delayer answers.
void test_prefill_delayer_rides_the_prefill_gate() {
  using qvac_grid::PrefillDelayer;
  SchedulerConfig config;
  config.prefill_decode_interval = 0;
  config.prefill.page_size = 4;
  config.prefill.max_prefill_tokens = 64;
  config.prefill.chunked_prefill_size = 8;
  Scheduler scheduler(config);
  std::string calls;
  bool peer_prefillable = false;
  std::vector<PrefillDelayer::Row> sent;
  std::vector<PrefillDelayer::Output> released;
  bool threw = false;
  try {
    scheduler.set_prefill_delayer({}, [](const PrefillDelayer::Row& row) {
      return std::vector<PrefillDelayer::Row>{row};
    }, {});
  } catch (const std::logic_error&) { threw = true; }
  expect(threw && !scheduler.has_prefill_delayer(), "a delayer was installed without the gate");
  scheduler.set_spec_dp_prefill_gate([&](const ScheduleBatch*) {
    calls += 'S';
    return false;
  });
  scheduler.set_prefill_delayer(
      {.max_delay_passes = 4, .num_dp_ranks = 2, .attn_dp_enabled = true},
      [&](const PrefillDelayer::Row& local) {
        calls += 'G';
        sent.push_back(local);
        return std::vector<PrefillDelayer::Row>{local, {peer_prefillable, 0, 0, 0, 0, 0}};
      },
      [] { return 0.5; },
      [&](const PrefillDelayer::Output& out) { released.push_back(out); });

  auto plan = scheduler.get_next_batch_to_run(resources(1000));
  expect(!plan.batch_to_run && calls == "GS" && sent.back()[0] == 0,
         "an empty shard did not report that it cannot prefill");
  scheduler.skip_prefill_delayer_pass();
  expect(calls == "GSG" && sent.back()[0] == 0, "a skipped pass did not report");
  calls.clear();
  auto first = make_req("first", 12, 4);
  expect(scheduler.submit(first), "delayer submit");
  for (int pass = 0; pass < 3; ++pass) {
    plan = scheduler.get_next_batch_to_run(resources(1000));
    expect(!plan.batch_to_run && scheduler.waiting_queue().size() == 1 && sent.back()[0] == 1 &&
               sent.back()[4] == 1, "a prefill its peer cannot join was not delayed");
  }
  expect(calls == "GSGSGS" && released.empty(), "the delayer left the gate's cadence");
  calls.clear();
  // The pass limit releases the prefill; the request is longer than a chunk.
  auto batch = require_batch(scheduler.get_next_batch_to_run(resources(1000)),
                             ForwardMode::EXTEND, "delayer timeout");
  expect(calls == "GS" && released.size() == 1 &&
             released[0].reason == PrefillDelayer::Reason::kWaitTimeout &&
             released[0].wait_forward_passes == 3 && batch.reqs[0]->extend_range->size() == 8,
         "the pass limit did not release the prefill");
  (void)scheduler.complete_prefill(batch, {});
  // A second request waits on the mixed answer; the chunk continues.
  auto second = make_req("second", 4, 4);
  expect(scheduler.submit(second), "delayer second submit");
  batch = require_batch(scheduler.get_next_batch_to_run(resources(1000)),
                        ForwardMode::EXTEND, "delayed pass with a chunk");
  expect(batch.reqs.size() == 1 && batch.reqs[0]->rid == "first" && calls == "GSGS" &&
             scheduler.waiting_queue().size() == 1,
         "a mid-chunk shard did not prefill through the delay");
  (void)scheduler.complete_prefill(batch, final_results(batch));
  peer_prefillable = true;
  batch = require_batch(scheduler.get_next_batch_to_run(resources(1000)),
                        ForwardMode::EXTEND, "joined prefill");
  expect(batch.reqs.size() == 1 && batch.reqs[0]->rid == "second" && released.size() == 2 &&
             released[1].reason == PrefillDelayer::Reason::kWaitSuccess &&
             // The largest of the admitted batches and the delayed attempts.
             sent.back()[3] == 1,
         "the peers' prefill did not release the delay");
  // Decode-only planning runs neither the gate nor the delayer.
  (void)scheduler.complete_prefill(batch, final_results(batch));
  calls.clear();
  (void)scheduler.get_next_batch_to_run(resources(1000), qvac_grid::PlanScope::kDecodeOnly);
  expect(calls.empty(), "decode-only planning entered the prefill negotiation");
}

void test_retraction_queue_limit() {
  SchedulerConfig config;
  config.prefill_decode_interval = 0;
  config.prefill.page_size = 1;
  config.prefill.max_prefill_tokens = 64;
  config.prefill.chunked_prefill_size = 64;
  config.max_queued_requests = 1;
  Scheduler scheduler(config);
  auto running = make_req("running", 4, 8);
  expect(scheduler.submit(running), "running submit failed");
  auto prefill = require_batch(scheduler.get_next_batch_to_run(resources(1000)),
                              ForwardMode::EXTEND, "prefill");
  (void)scheduler.complete_prefill(prefill, final_results(prefill, 7));
  auto decode = require_batch(scheduler.get_next_batch_to_run(resources(1000)),
                             ForwardMode::DECODE, "decode");
  auto waiting = make_req("waiting", 4, 8);
  expect(!scheduler.abort_on_queued_limit(waiting), "running counted in queue limit");
  expect(scheduler.submit(waiting), "waiting submit failed");
  auto output = scheduler.complete_decode(decode, {
      DecodeResult{.rid = running->rid, .rng_advance = 0, .retracted = true}});
  expect(output.events.size() == 1 && running->finished_reason->status_code == 503,
         "retraction bypassed queue limit");
  expect(scheduler.waiting_queue().size() == 1 &&
         scheduler.waiting_queue().front() == waiting, "retraction replaced waiting row");
}

void test_queued_request_limit() {
  SchedulerConfig config;
  config.max_queued_requests = 2;
  for (bool priority : {false, true}) {
    for (bool low_first : {false, true}) {
      config.enable_priority_scheduling = priority;
      config.schedule_low_priority_values_first = low_first;
      Scheduler scheduler(config);
      auto first = make_req("first", 1), second = make_req("second", 1);
      first->priority = second->priority = 3;
      expect(!scheduler.abort_on_queued_limit(first), "empty queue rejected");
      expect(scheduler.submit(first), "first submit");
      expect(!scheduler.abort_on_queued_limit(second), "limit boundary rejected");
      expect(scheduler.submit(second), "second submit");
      auto equal = make_req("equal", 1);
      equal->priority = 3;
      expect(scheduler.abort_on_queued_limit(equal) == equal, "tie evicted existing");
      expect(equal->finished_reason->status_code == 503 &&
             equal->finished_reason->message == "The request queue is full.",
             "queue abort differs from upstream");
      auto better = make_req("better", 1);
      better->priority = low_first ? 2 : 4;
      auto rejected = scheduler.abort_on_queued_limit(better);
      expect(rejected == (priority ? second : better), "wrong priority victim");
      if (priority) {
        expect(rejected->finished_reason->message ==
                   "The request is aborted by a higher priority request.",
               "eviction message differs from upstream");
        expect(scheduler.waiting_queue().size() == 1 && scheduler.submit(better),
               "evicted row retained");
      }
    }
  }
  config.max_queued_requests = 0;
  Scheduler zero(config);
  auto req = make_req("zero", 1);
  expect(zero.abort_on_queued_limit(req) == req, "zero limit accepted");
  config.max_queued_requests.reset();
  Scheduler unlimited(config);
  for (int i = 0; i < 128; ++i) {
    auto next = make_req(std::to_string(i), 1);
    expect(!unlimited.abort_on_queued_limit(next) && unlimited.submit(next),
           "default queue has an implicit cap");
  }
}

void test_prefill_before_pending_decode_collection() {
  for (const bool abort : {false, true}) {
    SchedulerConfig config;
    config.prefill_decode_interval = 0;
    config.prefill.page_size = 4;
    bool storage_ready = true;
    qvac_grid::AdmissionHooks hooks;
    hooks.storage_prefetch_ready = [&](const Req &) { return storage_ready; };
    Scheduler scheduler(config, {}, std::move(hooks));
    auto running = make_req("running", 4, 16);
    admit_all(scheduler, {running});
    const auto decode = require_batch(
        scheduler.get_next_batch_to_run(resources(2000)), ForwardMode::DECODE,
        "pending decode");
    expect(!scheduler.get_new_batch_prefill(resources(2000)).batch_to_run &&
               scheduler.inflight_batch() && running->output_ids.size() == 1,
           "failed admission consumed the pending decode");
    auto waiting = make_req("waiting", 8, 8);
    expect(scheduler.submit(waiting), "enqueue next prefill");
    storage_ready = false;
    expect(!scheduler.get_new_batch_prefill(resources(2000)).batch_to_run &&
               scheduler.inflight_batch() &&
               scheduler.inflight_batch()->reqs == decode.reqs &&
               scheduler.waiting_queue().size() == 1 &&
               running->output_ids.size() == 1,
           "pending storage prefetch consumed the previous verify");
    storage_ready = true;
    const auto prefill = require_batch(
        scheduler.get_new_batch_prefill(resources(2000)), ForwardMode::EXTEND,
        "prefill before decode collection");
    expect(prefill.reqs == std::vector<ReqPtr>{waiting} &&
               running->output_ids.size() == 1 &&
               scheduler.inflight_batch()->reqs == prefill.reqs,
           "prefill admission processed the preceding decode");
    if (abort) (void)scheduler.abort_request(running->rid);
    const auto output = scheduler.complete_decode(
        decode, {{.rid = running->rid, .token_ids = {101, 102}}});
    expect(output.events.size() == 1 && running->finished() == abort &&
               scheduler.inflight_batch() &&
               scheduler.inflight_batch()->reqs == prefill.reqs,
           "queued decode completion lost the new prefill or its abort");
    if (!abort)
      expect(running->output_ids.size() == 3 &&
                 running->output_ids.back() == 102,
             "queued verify lost accepted tokens");
    (void)scheduler.complete_prefill(prefill, final_results(prefill));
    expect(!scheduler.inflight_batch() && waiting->output_ids.size() == 1,
           "next prefill did not retain its completion ownership");
  }
}

void test_overlap_prefill_merge_before_collection() {
  SchedulerConfig config;
  config.prefill.chunked_prefill_size = 4;
  config.prefill_decode_interval = 0;
  Scheduler scheduler(config);
  const auto req = make_req("chunk", 10);
  expect(scheduler.submit(req), "overlap chunk submit");
  auto first = require_batch(scheduler.get_next_batch_to_run(resources(100)),
                             ForwardMode::EXTEND, "overlap first chunk");
  scheduler.merge_last_batch(first);
  expect(req->kv.kv_committed_len == 4 && req->kv.kv_allocated_len == 4 &&
             req->output_ids.empty() && scheduler.running_batch().empty(),
         "middle chunk merge must advance ownership without an output");
  auto second = require_batch(scheduler.get_next_batch_to_run(resources(96)),
                              ForwardMode::EXTEND, "overlap second chunk");
  expect(second.prefix_lens == std::vector<std::int64_t>{4} &&
             second.extend_lens == std::vector<std::int64_t>{4},
         "next chunk was not planned before the previous host result");
  expect(scheduler.complete_prefill(first, {}).empty() &&
             scheduler.inflight_batch().has_value() && req->extend_range &&
             req->extend_range->begin == 4 && req->extend_range->end == 8 &&
             req->kv.kv_committed_len == 4 && req->kv.kv_allocated_len == 4,
         "old chunk result changed next chunk or charged KV twice");
  scheduler.merge_last_batch(second);
  auto final = require_batch(scheduler.get_next_batch_to_run(resources(92)),
                             ForwardMode::EXTEND, "overlap final chunk");
  expect(scheduler.complete_prefill(second, {}).empty() &&
             req->extend_range->begin == 8 && req->extend_range->end == 10,
         "middle result consumed the final chunk range");
  scheduler.merge_last_batch(final);
  expect(scheduler.running_batch().reqs == std::vector<ReqPtr>{req} &&
             req->output_ids.empty() && req->kv.kv_committed_len == 10 &&
             req->kv.kv_allocated_len == 10,
         "final prefill was not merged independently of host sampling");
  const auto output = scheduler.complete_prefill(final, {{req->rid, 100}});
  expect(output.events.size() == 1 && req->output_ids == std::vector<std::int64_t>{100} &&
             req->kv.kv_committed_len == 10 && req->kv.kv_allocated_len == 10 &&
             scheduler.running_batch().reqs.size() == 1,
         "final collection duplicated lifecycle or lost its sampled token");

  Scheduler terminal_scheduler(config);
  auto terminal = make_req("terminal", 2, 1);
  expect(terminal_scheduler.submit(terminal), "terminal prefill submit");
  auto terminal_batch = require_batch(
      terminal_scheduler.get_next_batch_to_run(resources(100)), ForwardMode::EXTEND,
      "terminal prefill");
  terminal_scheduler.merge_last_batch(terminal_batch);
  expect(terminal_scheduler.running_batch().empty(),
         "predictable queued prefill length finish was admitted to decode");
  expect(terminal_scheduler.complete_prefill(terminal_batch, {{terminal->rid, 100}})
             .events.size() == 1 && terminal->finished(),
         "terminal queued prefill result was lost");

  Scheduler retracted_scheduler(config);
  auto retracted = make_req("retracted", 2);
  expect(retracted_scheduler.submit(retracted), "queued retraction submit");
  auto retracted_batch = require_batch(
      retracted_scheduler.get_next_batch_to_run(resources(100)), ForwardMode::EXTEND,
      "queued retraction prefill");
  retracted_scheduler.merge_last_batch(retracted_batch);
  retracted->reset_for_retract();
  expect(retracted_scheduler.complete_prefill(retracted_batch, {{retracted->rid, 100}})
             .empty() && retracted->output_ids.empty() && retracted->kv.is_released(),
         "queued result resurrected a retracted prefill");
}

void test_drop_finished_planned_decode_rows() {
  // A row the previous extend finished (EOS on its first token) cannot stay in
  // the decode planned before that result; an all-finished plan is dropped.
  SchedulerConfig config;
  config.prefill_decode_interval = 0;
  config.decode_reserve_tokens = 4;
  Scheduler scheduler(config);
  auto eos = make_req("eos-first-token", 4, 16);
  auto live = make_req("live", 4, 16);
  admit_all(scheduler, {eos, live});
  auto planned = require_batch(scheduler.get_next_batch_to_run(resources(100)),
                               ForwardMode::DECODE, "planned decode");
  expect(!scheduler.drop_finished_planned_decode_rows(planned) && planned.reqs.size() == 2,
         "unfinished rows were dropped from the planned decode");
  eos->finished_reason = qvac_grid::FinishReason{qvac_grid::FinishReason::Kind::kStop};
  expect(!scheduler.drop_finished_planned_decode_rows(planned) && planned.reqs.size() == 1 &&
             planned.reqs[0]->rid == live->rid && planned.reservations.size() <= 1,
         "a finished row stayed in the planned decode");
  live->finished_reason = qvac_grid::FinishReason{qvac_grid::FinishReason::Kind::kStop};
  expect(scheduler.drop_finished_planned_decode_rows(planned) && planned.reqs.empty(),
         "an all-finished planned decode was not reported empty");
}

int main() {
  try {
    test_prefill_before_pending_decode_collection();
    test_overlap_prefill_merge_before_collection();
    test_queued_request_limit();
    test_retraction_queue_limit();
    test_prefill_delayer_rides_the_prefill_gate();
    test_prefill_decode_interval();
    test_request_timeout_from_environment();
    test_decode_only_scope_never_admits();
    test_launched_decode_does_not_check_capacity_again();
    test_retracted_decode_keeps_tokens_and_requeues();
    test_names_coexist_and_policy();
    test_explicit_speculative_commit_and_grammar_abort();
    test_strict_budget_and_slots();
    test_separate_swa_and_decode_verify_reservations();
    test_prefill_workspace_admission();
    test_exact_chunk_fill_admission();
    test_prefill_only_completion();
    test_chunk_tokens_and_ownership();
    test_chunked_request_stash_and_admission_gate();
    test_admission_rows_and_empty_no_token_latch();
    test_mixed_construction_and_results();
    test_priority_preemption_atomicity();
    test_priority_preemption_thresholds_ties_and_atomicity();
    test_inflight_length_finish_ownership();
    test_ignore_eos_running_reservation();
    test_new_token_ratio_tracker_decay_reset_and_min_boundaries();
    test_finished_decode_preserves_prefill_admission_order();
    test_mixed_prefill_filters_finished_decode_rows();
    test_swa_admission_retries_after_window_eviction();
    test_abort_idempotence();
    test_upstream_request_timeouts();
    test_polled_timeout_aborts();
    test_deferred_chunk_abort_race();
    test_abort_waiting_retained_inflight_decode_and_finished_races();
    test_hooked_retraction_follows_upstream();
    test_hooked_preemption_releases_through_release_req();
    test_running_abort_rides_next_step_and_inserts();
    test_drop_finished_planned_decode_rows();
  } catch (const std::exception& error) {
    std::cerr << "scheduler_smoke failure: " << error.what() << "\n";
    return 1;
  }
  std::cout << "scheduler=ok\n"
            << "type_coexistence=true\n"
            << "mixed_prefill_decode=true\n"
            << "first_prefill_token=true\n"
            << "priority_preemption=true\n"
            << "recurrent_slots=true\n"
            << "prefill_workspace_admission=true\n"
            << "exact_kv_ownership=true\n"
            << "deferred_abort=true\n"
            << "hooked_retraction=upstream\n"
            << "running_abort_inserts=true\n"
            << "decode_only_scope=true\n"
            << "upstream_request_timeouts=true\n"
            << "lifecycle_flags=true\n";
  return 0;
}
