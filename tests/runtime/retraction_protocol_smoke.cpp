// CPU: a real 9-token KV allocator forces scheduler retraction, then replay.
// Follow its cumulative counter through MsgPack, RequestManager and /generate.
#include "qvac_grid/mem_cache/hybrid_prefix_cache.h"
#include "qvac_grid/managers/request_manager.h"
#include "qvac_grid/managers/scheduler_loop.h"
#define main qvac_grid_http_server_main
#include "../../src/entrypoints/http_server.cpp"
#undef main

#include <chrono>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>

using namespace qvac_grid;
namespace {
void require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}
}
int main() {
  try {
    HybridPrefixCacheConfig cc;
    cc.page_size = 1; cc.kv_slots = 9; cc.mamba_slots = 0;
    cc.enable_radix = false; cc.checkpoint_grid = 0; cc.track_interval = 0;
    HybridPrefixCache cache(cc, {});
    std::map<std::string, HybridCacheRequest> rows;
    std::map<std::string, ReqPtr> requests;
    std::set<std::string> live;
    auto key = [](const Req& r) {
      auto ids = r.origin_input_ids;
      ids.insert(ids.end(), r.output_ids.begin(), r.output_ids.end());
      return ids;
    };
    auto observation = [&] {
      ResourceObservation r;
      r.available_kv_tokens = cache.available_kv();
      r.available_request_slots = 2;
      r.available_prefill_workspace_tokens = 32;
      return r;
    };
    auto release = [&](const ReqPtr& r, bool insert) {
      if (live.erase(r->rid)) cache.release(rows.at(r->rid), key(*r), insert);
    };
    AdmissionHooks admission;
    admission.match_prefix = [&](Req& r) {
      r.num_matched_prefix_tokens = cache.match(rows[r.rid], key(r), 0);
    };
    admission.admit = [&](Req& r) { cache.admit(rows.at(r.rid)); live.insert(r.rid); };
    admission.observe_resources = observation;
    RetractionHooks retract;
    retract.check_decode_capacity = [&](auto n) { return cache.check_decode_capacity(n); };
    retract.release_req = [&](const ReqPtr& r, auto) { release(r, false); };
    // The retraction warning's observers: started before the first release,
    // finished once, after a failed (not forced) check_decode_mem.
    std::int64_t kv_before = -1, kv_gained = -1, started = 0, finished_events = 0;
    retract.retraction_started = [&] {
      require(live.size() == 2, "retraction_started after a release");
      kv_before = cache.available_kv();
      ++started;
    };
    retract.retraction_finished = [&](const RetractDecodeResult& result, double) {
      require(started == finished_events + 1, "retraction_finished without retraction_started");
      require(!result.fitted && result.retracted.size() == 1 && !result.aborted &&
                  result.kept.size() == 1, "retraction result differs");
      kv_gained = cache.available_kv() - kv_before;
      ++finished_events;
    };
    SchedulerConfig cfg;
    cfg.prefill.page_size = 1; cfg.prefill.max_prefill_tokens = 32;
    cfg.prefill.new_token_ratio = 0.01; cfg.prefill_decode_interval = 0;
    Scheduler scheduler(cfg, {}, admission, retract);
    RequestManager manager;
    for (const auto* id : {"a", "b"}) {
      auto r = std::make_shared<Req>(id, std::vector<std::int64_t>(1, id[0]), 5);
      requests[id] = r;
      if (r->rid == "a") require(scheduler.submit(r), "submit failed");
      GenerationResult initial; initial.request_id = id;
      initial.prompt_token_ids.assign(1, id[0]);
      manager.add(initial, true);
    }
    std::size_t finished = 0;
    for (std::uint64_t epoch = 1; epoch < 32 && finished < 2; ++epoch) {
      auto plan = scheduler.get_next_batch_to_run(observation());
      require(plan.batch_to_run.has_value(), "scheduler stalled");
      const auto& batch = *plan.batch_to_run;
      SchedulerOutputBatch output;
      if (batch.forward_mode == ForwardMode::EXTEND) {
        std::vector<HybridExtendRow> extends;
        std::vector<PrefillResult> results;
        for (std::size_t i = 0; i < batch.reqs.size(); ++i) {
          const auto& r = batch.reqs[i];
          extends.push_back({&rows.at(r->rid), batch.prefix_lens[i], batch.extend_lens[i]});
          results.push_back({.rid = r->rid, .token_id = 7});
        }
        (void)cache.prepare_extend(extends);
        output = scheduler.complete_prefill(batch, results);
      } else {
        std::vector<HybridCacheRequest*> decode;
        std::vector<DecodeResult> results;
        for (const auto& r : batch.reqs) {
          decode.push_back(&rows.at(r->rid));
          results.push_back({.rid = r->rid, .token_ids = {7}});
        }
        (void)cache.prepare_decode(decode);
        output = scheduler.complete_decode(batch, results);
      }
      std::vector<scheduler_ipc::RequestMetrics> metrics;
      for (const auto& event : output.events) {
        const auto& r = requests.at(event.rid);
        scheduler_ipc::RequestMetrics m;
        m.prompt_tokens = 1; m.completion_tokens = r->output_ids.size();
        m.retraction_count = r->retraction_count;
        metrics.push_back(m);
      }
      if (auto wire = make_batch_token_output(output, metrics, epoch, "")) {
        const auto decoded = scheduler_ipc::decode(scheduler_ipc::encode(*wire));
        const auto& out = std::get<scheduler_ipc::BatchTokenIDOutput>(decoded);
        require(out == *wire, "counter lost in IPC");
        for (std::size_t i = 0; i < out.request_ids.size(); ++i) {
          RequestManager::Output o;
          o.request_id = out.request_ids[i]; o.token_ids = out.output_token_ids[i];
          if (out.finish_reasons[i]) {
            o.finish_reason = GenerationFinishReason{GenerationFinishReasonKind::Length};
            ++finished;
          }
          manager.apply(std::move(o), [&](GenerationResult& r) {
            r.retraction_count = out.metrics[i].retraction_count;
          });
        }
      }
      for (const auto& r : output.releases) release(requests.at(r.rid), r.insert);
      // Admission discounts the running request's remaining output, as the
      // pin does. Staggered arrival therefore overcommits this real KV pool.
      if (epoch == 1) require(scheduler.submit(requests.at("b")), "second submit failed");
    }
    require(finished == 2, "retracted request did not resume/finish");
    require(requests.at("a")->retraction_count + requests.at("b")->retraction_count == 1,
            "tiny pool did not force exactly one retraction");
    require(started == 1 && finished_events == 1, "retraction observers did not run once");
    require(kv_gained > 0, "retraction freed no KV tokens");
    std::uint64_t last_count = 0;
    while (auto event = manager.wait_event(std::chrono::milliseconds(0))) {
      http::MetaInfo meta; meta.id = event->request_id;
      meta.retraction_count = event->retraction_count;
      const auto parsed_meta = json::parse(http::meta_info_json(meta));
      require(parsed_meta.at("num_retractions").integer() == event->retraction_count,
              "stream meta_info lost retractions");
      last_count += event->finish_reason ? event->retraction_count : 0;
    }
    require(last_count == 1, "terminal stream counter differs");
    for (const auto* id : {"a", "b"}) {
      const auto result = manager.wait(id);
      require(result.retraction_count == requests.at(id)->retraction_count,
              "finished result counter differs");
    }
    require(cache.available_kv() == 9, "KV leaked");
    std::cout << "tiny_pool=9 retractions=1 observed_gain=" << kv_gained
              << " ipc=exact stream=exact final=exact\n";
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n'; return 1;
  }
}
