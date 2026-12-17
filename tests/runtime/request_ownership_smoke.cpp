#include "qvac_grid/scheduler/scheduler.h"

#include <iostream>
#include <stdexcept>
#include <string_view>

using namespace qvac_grid;

namespace {
void check(bool value, const char* message) {
  if (!value) throw std::runtime_error(message);
}
ReqPtr request(const char* id, std::size_t length = 2, std::int64_t output = 4) {
  return std::make_shared<Req>(id, std::vector<SchedulerTokenId>(length, 1), output);
}
ResourceObservation resources(std::int64_t kv = 1000) {
  return {.available_kv_tokens = kv, .available_request_slots = 16,
          .available_recurrent_slots = 16, .available_prefill_workspace_tokens = 1000};
}
void owner(const ReqPtr& req, ListKind kind) {
  check(req->owner_list && req->owner_list->kind() == kind, "wrong request owner");
}
void lists() {
  ReqList waiting(ListKind::Waiting), decoding(ListKind::Decoding);
  auto a = request("a"), b = request("b"), c = request("c");
  move_requests({a, b, c}, waiting);
  waiting.reorder({c, a, b});
  move_requests({a}, decoding);
  check(waiting.size() == 2 && decoding.size() == 1, "move lost membership");
  move_requests({a}, waiting, 1);
  check(waiting.items() == ReqList::Items({c, a, b}), "rejoin kept a stale entry");
  for (const auto& invalid : {ReqList::Items{a}, ReqList::Items{a, a}}) {
    bool rejected = false;
    try { move_requests(invalid, waiting); } catch (const std::logic_error&) { rejected = true; }
    check(rejected && waiting.size() == 3, "invalid move mutated ownership");
  }
  bool rejected = false;
  try { waiting.reorder({a, a, b}); } catch (const std::logic_error&) { rejected = true; }
  check(rejected && waiting.items().front() == c, "invalid reorder mutated queue");
  a->kv.request_slot_reserved = true;
  a->kv.recurrent_slot_reserved = true;
  a->kv.kv_allocated_len = 8;
  const auto retracted = RequestRetirer::retract(a);
  check(retracted.kv_tokens == 8 && retracted.request_slots == 1 &&
        retracted.recurrent_slots == 1 && !retracted.insert, "retraction accounting");
  owner(a, ListKind::Waiting);
  const auto released = RequestRetirer::release(a);
  check(!a->owner_list && released.kv_tokens == 0 && waiting.size() == 2,
        "terminal release did not detach exactly once");
  (void)RequestRetirer::release(a);
  check(waiting.size() == 2, "duplicate retirement changed list length");
  {
    ReqList temporary(ListKind::Deferred);
    move_requests({a}, temporary);
  }
  check(!a->owner_list, "destroyed list left a dangling owner");
}
void scheduler_lifecycle() {
  Scheduler scheduler(SchedulerConfig{});
  auto req = request("finish", 2, 2);
  check(scheduler.submit(req), "submit failed");
  owner(req, ListKind::Waiting);
  auto prefill = *scheduler.get_next_batch_to_run(resources()).batch_to_run;
  owner(req, ListKind::PrefillLaunched);
  (void)scheduler.complete_prefill(prefill, {{req->rid, 7}});
  owner(req, ListKind::Decoding);
  auto decode = *scheduler.get_next_batch_to_run(resources()).batch_to_run;
  const auto finishing = scheduler.filter_finishing_inflight(decode);
  check(finishing.size() == 1, "length-finishing row not retained");
  owner(req, ListKind::Deferred);
  // The request left the next running batch but still belongs to its result.
  check(scheduler.abort_request(req->rid).output.events.empty(), "abort freed a launched row");
  owner(req, ListKind::Deferred);
  auto output = scheduler.complete_decode(decode, {{req->rid, 8}});
  check(output.events.size() == 1 && output.releases.size() == 1 && !req->owner_list,
        "overlap completion failed to retire");
  check(scheduler.abort_request(req->rid).output.empty(), "abort repeated a final output");
  const auto terminal_tokens = req->output_ids;
  auto stale = scheduler.complete_decode(decode, {{req->rid, 99}});
  check(stale.empty() && req->output_ids == terminal_tokens && !req->owner_list &&
        req->kv.is_released(), "stale decode changed a retired request");

  auto waiting = request("queued");
  check(scheduler.submit(waiting), "queued submit failed");
  auto aborted = scheduler.abort_request(waiting->rid);
  check(aborted.output.events.size() == 1 && !waiting->owner_list &&
        scheduler.waiting_queue().empty(), "unadmitted abort retained its owner");
}
void queued_result_abort() {
  Scheduler scheduler(SchedulerConfig{});
  auto a = request("queued-result"), b = request("new-prefill");
  check(scheduler.submit(a), "first submit");
  auto first = *scheduler.get_next_batch_to_run(resources()).batch_to_run;
  (void)scheduler.complete_prefill(first, {{a->rid, 5}});
  auto decode = *scheduler.get_next_batch_to_run(resources()).batch_to_run;
  check(scheduler.submit(b), "overlap submit");
  auto next = scheduler.get_new_batch_prefill(resources());
  check(next.batch_to_run.has_value(), "overlap prefill missing");
  auto aborted = scheduler.abort_request(a->rid);
  check(aborted.output.empty() && a->abort_pending, "queued decode aborted before result");
  (void)scheduler.complete_decode(decode, {{a->rid, 6}});
  check(!a->owner_list && b->owner_list, "queued result released the wrong owner");
  // Consensus/rank failure requests immediate cleanup after the worker drains.
  auto failed = scheduler.abort_request(b->rid, false, false);
  check(failed.output.events.size() == 1 && !b->owner_list && !scheduler.inflight_batch(),
        "rank failure retained launched ownership");
}
void health_and_chunks() {
  SchedulerConfig config;
  config.prefill.chunked_prefill_size = 4;
  std::size_t admission_matches = 0;
  AdmissionHooks hooks;
  hooks.match_prefix = [&](Req&) { ++admission_matches; };
  Scheduler scheduler(config, {}, hooks);
  auto chunk = request("chunk", 12), queued = request("waiting", 1);
  check(scheduler.submit(chunk), "chunk submit");
  auto first = *scheduler.get_next_batch_to_run(resources()).batch_to_run;
  (void)scheduler.complete_prefill(first, {});
  owner(chunk, ListKind::Chunked);
  auto probe = request("HEALTH_CHECK_waiting", 1, 1);
  check(scheduler.submit(queued) && scheduler.submit(probe), "queue submit");
  // No chunk budget: acknowledge health, but don't admit work ahead of it.
  admission_matches = 0;
  auto parked = scheduler.get_next_batch_to_run(resources(0));
  check(!parked.batch_to_run && scheduler.chunked_req() == chunk &&
        scheduler.waiting_queue() == ReqList::Items{queued}, "parked chunk lost its queue");
  check(parked.output.events.size() == 1 && parked.output.events[0].rid == probe->rid &&
        !probe->owner_list && probe->output_ids.empty(), "health acknowledgement allocated work");
  owner(chunk, ListKind::Chunked);
  check(admission_matches == 0, "parked chunk scanned a waiting candidate");
  auto resumed = *scheduler.get_next_batch_to_run(resources()).batch_to_run;
  owner(chunk, ListKind::PrefillLaunched);
  (void)scheduler.abort_request(chunk->rid);
  check(chunk->abort_pending && chunk->owner_list, "chunk abort freed an inflight row");
  auto done = scheduler.complete_prefill(resumed, {});
  check(done.events.size() == 1 && !chunk->owner_list, "chunk abort did not settle");

  Scheduler lone(config);
  auto health = request("HEALTH_CHECK_lone", 1, 1);
  check(lone.submit(health), "lone health submit");
  auto plan = lone.get_next_batch_to_run(resources());
  check(plan.batch_to_run && plan.output.empty(), "lone probe skipped the model");
  auto out = lone.complete_prefill(*plan.batch_to_run, {{health->rid, 2}});
  check(out.events.size() == 1 && !health->owner_list, "lone health completion");

  Scheduler full(config);
  auto waiting_probe = request("HEALTH_CHECK_no_row", 1, 1);
  check(full.submit(request("work")) && full.submit(waiting_probe), "full queue submit");
  auto no_rows = resources();
  no_rows.available_request_slots = 0;
  auto blocked = full.get_next_batch_to_run(no_rows);
  check(blocked.output.empty() && !blocked.batch_to_run && !waiting_probe->finished(),
        "row-capacity early return acknowledged a probe");
  owner(waiting_probe, ListKind::Waiting);
}

void upstream_trace() {
  ReqList waiting(ListKind::Waiting), decoding(ListKind::Decoding);
  auto a = request("a"), b = request("b"), c = request("c");
  const auto show = [&] {
    for (const auto& req : waiting.items()) std::cout << req->rid << ',';
    std::cout << '|';
    for (const auto& req : decoding.items()) std::cout << req->rid << ',';
    std::cout << '\n';
  };
  move_requests({a, b, c}, waiting); show();
  move_requests({b}, decoding); show();
  move_requests({b}, waiting, 0); show();
  waiting.reorder({c, b, a}); show();
  (void)RequestRetirer::release(b); show();
  move_requests(waiting.items(), decoding); show();
  (void)RequestRetirer::release(c); show();

  for (const bool busy : {false, true}) {
    Scheduler scheduler(SchedulerConfig{});
    auto probe = request("HEALTH_CHECK_probe", 1, 1);
    if (busy) check(scheduler.submit(request("work")), "trace work submit");
    check(scheduler.submit(probe), "trace probe submit");
    auto plan = scheduler.get_next_batch_to_run(resources());
    std::cout << "health:" << busy << ':' << probe->finished() << ':'
              << plan.output.events.size() << '\n';
  }
}
}

int main(int argc, char** argv) {
  try {
    if (argc == 2 && std::string_view(argv[1]) == "--upstream-trace") upstream_trace();
    else { lists(); scheduler_lifecycle(); queued_result_abort(); health_and_chunks(); }
  }
  catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
  return 0;
}
