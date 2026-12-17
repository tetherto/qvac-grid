// get_next_batch_to_run filters finished rows before prefill every step: a
// finished row frees its max_running_requests slot and clears a
// stale batch_is_full, also on the overlap path that skips planning, and
// when a finished row that rode a step (its request row still held) leaves.
#include "qvac_grid/scheduler/scheduler.h"

#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

namespace {

qvac_grid::ReqPtr make_req(const std::string &rid, std::int64_t max_new_tokens) {
  return std::make_shared<qvac_grid::Req>(
      rid, std::vector<qvac_grid::SchedulerTokenId>{1, 2, 3, 4}, max_new_tokens);
}

qvac_grid::ResourceObservation resources(std::int64_t request_slots) {
  return qvac_grid::ResourceObservation{
      .available_kv_tokens = 2000,
      .available_request_slots = request_slots,
      .available_recurrent_slots = -1,
      .available_prefill_workspace_tokens = 16384,
  };
}

}  // namespace

int main() {
  qvac_grid::SchedulerConfig config;
  config.max_running_requests = 4;
  qvac_grid::ScheduleBatch running;
  for (int row = 0; row < 4; ++row)
    running.reqs.push_back(std::make_shared<qvac_grid::Req>(
        std::to_string(row), std::vector<qvac_grid::SchedulerTokenId>{1}, 8));
  running.batch_is_full = true;
  int failures = 0;
  auto expect = [&](const char *name, bool actual, bool expected) {
    if (actual != expected) ++failures;
    std::cout << name << '=' << actual << '\n';
  };
  expect("full_by_count", qvac_grid::prefill_admission_blocked(running, config), true);
  running.reqs[1]->finished_reason = qvac_grid::FinishReason{
      qvac_grid::FinishReason::Kind::kLength, "length"};
  expect("finished_row_frees_slot",
         qvac_grid::prefill_admission_blocked(running, config), false);
  config.max_running_requests = 8;
  running.reqs[1]->finished_reason.reset();
  expect("full_by_tokens", qvac_grid::prefill_admission_blocked(running, config), true);
  running.reqs[2]->finished_reason = qvac_grid::FinishReason{
      qvac_grid::FinishReason::Kind::kLength, "length"};
  expect("finished_row_clears_full",
         qvac_grid::prefill_admission_blocked(running, config), false);
  config.enable_priority_preemption = true;
  running.reqs[2]->finished_reason.reset();
  expect("priority_preemption", qvac_grid::prefill_admission_blocked(running, config), false);

  // A finished row riding the next step still holds its request row, so
  // admission latches batch_is_full; its leaving reopens admission.
  qvac_grid::SchedulerConfig ride_config;
  ride_config.max_running_requests = 2;
  ride_config.prefill_decode_interval = 0;
  qvac_grid::RetractionHooks hooks;
  hooks.check_decode_capacity = [](std::int64_t) { return true; };
  hooks.release_req = [](const qvac_grid::ReqPtr &, std::size_t) {
    throw std::runtime_error("no retraction expected");
  };
  qvac_grid::Scheduler scheduler(ride_config, {}, {}, hooks);
  auto live = make_req("live", 8);
  if (!scheduler.submit(live)) return 1;
  auto prefill = scheduler.get_next_batch_to_run(resources(2));
  if (!prefill.batch_to_run) return 1;
  (void)scheduler.complete_prefill(*prefill.batch_to_run,
                                   {{.rid = "live", .token_id = 7}});
  if (!scheduler.submit(make_req("waiting", 8))) return 1;
  auto decode = [&](std::int64_t request_slots, const char *name) {
    auto plan = scheduler.get_next_batch_to_run(resources(request_slots));
    const bool decoded = plan.batch_to_run &&
                         plan.batch_to_run->forward_mode == qvac_grid::ForwardMode::DECODE;
    expect(name, decoded, true);
    if (decoded)
      (void)scheduler.complete_decode(*plan.batch_to_run,
                                      {{.rid = "live", .token_id = 8}});
  };
  decode(0, "rider_holds_row_decodes");
  expect("rider_latches_full", scheduler.running_batch().batch_is_full, true);
  scheduler.finished_rows_left();
  auto admitted = scheduler.get_next_batch_to_run(resources(1));
  expect("rider_leaving_admits",
         admitted.batch_to_run &&
             admitted.batch_to_run->forward_mode == qvac_grid::ForwardMode::EXTEND &&
             admitted.batch_to_run->reqs.front()->rid == "waiting",
         true);

  // Native deviation (HiCache admission reopening): a memory refusal latches
  // batch_is_full while a request runs; device memory a HiCache receipt gives
  // back reopens admission before any request leaves.
  qvac_grid::ResourceObservation before = resources(4);
  qvac_grid::ResourceObservation after = before;
  expect("unchanged_memory", qvac_grid::memory_returned(before, after), false);
  after.evictable_kv_tokens += 96;
  expect("evictable_kv_returned", qvac_grid::memory_returned(before, after), true);
  after = before;
  before.available_recurrent_slots = after.available_recurrent_slots = 3;
  ++after.available_recurrent_slots;
  expect("recurrent_slot_returned", qvac_grid::memory_returned(before, after), true);
  after = before;
  before.available_swa_tokens = after.available_swa_tokens = 10;
  after.evictable_swa_tokens = 5;
  expect("swa_returned", qvac_grid::memory_returned(before, after), true);

  qvac_grid::SchedulerConfig memory_config;
  memory_config.max_running_requests = 4;
  memory_config.prefill_decode_interval = 0;
  qvac_grid::Scheduler memory_scheduler(memory_config, {}, {}, hooks);
  if (!memory_scheduler.submit(make_req("running", 64))) return 1;
  auto first = memory_scheduler.get_next_batch_to_run(resources(4));
  if (!first.batch_to_run) return 1;
  (void)memory_scheduler.complete_prefill(*first.batch_to_run,
                                          {{.rid = "running", .token_id = 7}});
  if (!memory_scheduler.submit(make_req("refused", 8))) return 1;
  auto locked = resources(4);
  locked.available_kv_tokens = 40;
  auto decode_running = [&](const qvac_grid::ResourceObservation &observed, const char *name) {
    auto plan = memory_scheduler.get_next_batch_to_run(observed);
    const bool decoded = plan.batch_to_run &&
                         plan.batch_to_run->forward_mode == qvac_grid::ForwardMode::DECODE;
    expect(name, decoded, true);
    if (decoded)
      (void)memory_scheduler.complete_decode(*plan.batch_to_run,
                                             {{.rid = "running", .token_id = 8}});
  };
  decode_running(locked, "memory_refusal_decodes");
  expect("memory_refusal_latches_full", memory_scheduler.running_batch().batch_is_full, true);
  decode_running(resources(4), "latched_full_waits");
  memory_scheduler.cache_memory_returned();
  auto reopened = memory_scheduler.get_next_batch_to_run(resources(4));
  expect("returned_memory_admits",
         reopened.batch_to_run &&
             reopened.batch_to_run->forward_mode == qvac_grid::ForwardMode::EXTEND &&
             reopened.batch_to_run->reqs.front()->rid == "refused",
         true);
  return failures == 0 ? 0 : 1;
}
