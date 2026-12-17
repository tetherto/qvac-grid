#include "qvac_grid/observability/metrics_collector.h"
#include "qvac_grid/managers/load_snapshot.h"
#include "qvac_grid/managers/request_manager.h"
#include "qvac_grid/managers/scheduler_components/metrics_reporter.h"
#include "qvac_grid/managers/scheduler_components/step_counters.h"
#include "qvac_grid/managers/scheduler_components/memory_usage.h"
#include "qvac_grid/observability/device_timer.h"
#include "qvac_grid/entrypoints/v1_loads.h"
#include "qvac_grid/entrypoints/http_json.h"
#include <cstdlib>
#include <cmath>
#include <iterator>
#include <iostream>
#include <thread>
#include <unistd.h>

using namespace qvac_grid;
namespace {
void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}
LoadSnapshot fixture() {
  LoadSnapshot load;
  load.timestamp = 1234.5;
  load.num_running_reqs = 2; load.num_waiting_reqs = 3;
  load.num_waiting_uncached_tokens = 100; load.num_used_tokens = 32;
  load.num_total_tokens = load.num_active_tokens = 132;
  load.max_total_num_tokens = 1024; load.max_running_requests = 8;
  load.token_usage = .0312; load.gen_throughput = 12.5; load.cache_hit_rate = .25;
  load.total_prefill_uncached_tokens = 72; load.total_prefill_busy_us = 900;
  load.queues = json::parse(R"({"waiting":3,"grammar":1,"paused":0,"retracted":0,"prealloc_ready":0})");
  load.speculative = json::parse(R"({"accept_length":2.5,"accept_rate":0.75})");
  load.accelerator = "Test device";
  load.decode_cuda_graph_bs = json::parse("[1,2,4,8]");
  load.prefill_cuda_graph_bs = json::parse("[4,8,16]");
  load.running_by_priority = json::parse(R"({"-3":2,"None":1})");
  load.waiting_by_priority = json::parse(R"({"8":2})");
  return load;
}
std::string metric_fixture() {
  TokenizerMetricsCollector metrics("model\"name\n", true);
  const auto labels = metrics.request_labels("-3");
  metrics.observe_time_to_first_token(labels, .2, true);
  metrics.observe_inter_token_latency(labels, .12, 3);
  metrics.observe_inter_token_latency(labels, .9, 0);
  metrics.observe_inter_token_latency(labels, .9, -1);
  const double tpot = .04;
  metrics.observe_one_finished_request(labels, 420, 4, 120, .32, true, 2, true, &tpot);
  metrics.observe_one_finished_request(labels, 700, 1, 0, 1.2, false, 0, false);
  metrics.observe_one_aborted_request();
  metrics.observe_get_loads(.001);
  return metrics.render();
}
std::size_t count(const std::string& text, std::string_view needle) {
  std::size_t result = 0;
  for (auto at = text.find(needle); at != std::string::npos; at = text.find(needle, at + 1)) ++result;
  return result;
}
// Attention DP: one scheduler per DP rank, each with its own series and
// state, under one exposition family; /v1/loads lists every rank.
void check_dp_ranks(const LoadSnapshot& base) {
  const auto plain = scheduler_metric_ranks(ParallelTopology(8, 1, 8));
  require(plain.size() == 1 && plain[0].tp_rank == 0 && plain[0].moe_ep_rank == 0 &&
          !plain[0].dp_rank, "TP without attention DP has one scheduler and no dp_rank");
  const auto dp8 = scheduler_metric_ranks(ParallelTopology(8, 8, 8));
  require(dp8.size() == 8, "one scheduler per attention DP rank");
  for (std::int64_t dp = 0; dp < 8; ++dp)
    require(dp8[dp].tp_rank == dp && dp8[dp].moe_ep_rank == dp && dp8[dp].pp_rank == 0 &&
            dp8[dp].dp_rank == dp, "DP8 EP8 leader ranks");
  // Leaders are the first rank of each attention TP group.
  const auto dp2 = scheduler_metric_ranks(ParallelTopology(8, 2, 4));
  require(dp2.size() == 2 && dp2[1].tp_rank == 4 && dp2[1].moe_ep_rank == 2 && dp2[1].dp_rank == 1,
          "DP2 EP4 leader ranks");
  const auto dp4_no_ep = scheduler_metric_ranks(ParallelTopology(4, 4, 1));
  require(dp4_no_ep[3].tp_rank == 3 && dp4_no_ep[3].moe_ep_rank == 0, "DP4 without EP");

  SchedulerMetricsCollector metrics("model", false, scheduler_metric_ranks(ParallelTopology(4, 4, 4)));
  std::vector<LoadSnapshot> loads;
  for (std::int64_t dp = 0; dp < 4; ++dp) {
    auto load = base;
    load.dp_rank = dp;
    // Ranks publish independently: a later rank's snapshot may be older.
    load.timestamp = 100. - dp;
    load.num_running_reqs = dp + 1; load.num_waiting_reqs = 0;
    load.gen_throughput = 10. * (dp + 1);
    load.running_by_priority = load.waiting_by_priority = json::Value();
    SchedulerMetricsReporter reporter;
    reporter.increment_decode_tokens(5 * (dp + 1));
    load.scheduler_counters = reporter.counters();
    load.scheduler_metrics = json::parse(R"({"token_usage":0.5})");
    loads.push_back(load);
    metrics.log_stats(load);
  }
  // Rank 0 advances; the others repeat their snapshots.
  loads[0].timestamp += 1.;
  SchedulerMetricsReporter advanced;
  advanced.increment_decode_tokens(7);
  loads[0].scheduler_counters = advanced.counters();
  for (const auto& load : loads) metrics.log_stats(load);
  const auto text = metrics.render();
  require(count(text, "# TYPE sglang:num_running_reqs gauge") == 1, "one family per metric");
  require(count(text, "\nsglang:num_running_reqs{") == 4, "one running series per DP rank");
  for (std::int64_t dp = 0; dp < 4; ++dp) {
    const auto rank = std::to_string(dp);
    const auto series = [&](std::string_view name, std::string_view mode, const std::string& value) {
      return std::string(name) + "{dp_rank=\"" + rank + "\",engine_type=\"unified\"," +
          (mode.empty() ? "" : "mode=\"" + std::string(mode) + "\",") + "model_name=\"model\",moe_ep_rank=\"" +
          rank + "\",pp_rank=\"0\",tp_rank=\"" + rank + "\"} " + value + "\n";
    };
    require(text.find(series("sglang:num_running_reqs", "", std::to_string(dp + 1))) != std::string::npos,
            "running requests per DP rank");
    require(text.find(series("sglang:gen_throughput", "", std::to_string(10 * (dp + 1)))) != std::string::npos,
            "generation throughput per DP rank");
    require(text.find(series("sglang:token_usage", "", "0.5")) != std::string::npos,
            "token usage per DP rank");
    // Counter deltas are per rank: rank 0 advanced to 7, the others repeated.
    const auto decode = dp == 0 ? 7 : 5 * (dp + 1);
    require(text.find(series("sglang:realtime_tokens_total", "decode", std::to_string(decode))) !=
            std::string::npos, "decode counter per DP rank");
  }
  auto unknown = base; unknown.dp_rank = 4;
  bool rejected = false;
  try { metrics.log_stats(unknown); } catch (const std::out_of_range&) { rejected = true; }
  require(rejected, "snapshot from an unknown DP rank rejected");

  const auto all = json::parse(get_loads_response(loads, 2).body);
  require(all.at("num_accelerators").integer() == 2, "accelerators per DP rank");
  require(all.at("loads").array().size() == 4, "every DP rank listed");
  std::int64_t running = 0;
  for (std::size_t dp = 0; dp < 4; ++dp) {
    require(all.at("loads").array()[dp].at("dp_rank").integer() == static_cast<std::int64_t>(dp),
            "loads in DP rank order");
    running += all.at("loads").array()[dp].at("num_running_reqs").integer();
  }
  require(running == 10, "loads sum over DP ranks");
  const auto one = json::parse(get_loads_response(loads, 2, 2).body).at("loads").array();
  require(one.size() == 1 && one[0].at("dp_rank").integer() == 2, "dp_rank filter");
  const auto exposition = get_loads_response(loads, 2, {}, "core", "prometheus").body;
  require(count(exposition, "# TYPE sglang_num_running_reqs gauge") == 1 &&
          count(exposition, "sglang_num_running_reqs{dp_rank=") == 4 &&
          exposition.find("sglang_num_running_reqs{dp_rank=\"3\"} 4\n") != std::string::npos,
          "Prometheus loads list every DP rank");
}
}
int main(int argc, char** argv) {
  std::filesystem::path path;
  try {
    const auto load = fixture();
    if (argc > 1 && std::string_view(argv[1]) == "--memory-usage") {
      const std::string input{std::istreambuf_iterator<char>(std::cin), {}};
      json::Value::Array results;
      const auto events = json::parse(input);
      for (const auto& event : events.array()) {
        ModelMemoryUsage usage;
        usage.weight_memory_usage_gb = event.at("weight").number();
        usage.kv_cache_memory_usage_gb = event.at("kv").number();
        usage.startup_available_gpu_memory_gb = event.at("available").number();
        for (const auto& [phase, value] : event.at("target").object())
          usage.graph_memory_usage[phase] = value.number();
        for (const auto& [phase, value] : event.at("draft").object())
          usage.draft_graph_memory_usage[phase] = value.number();
        auto snapshot = load;
        auto stats = json::parse(R"({"page_size":16,"num_pages":64,"context_len":4096})").object();
        stats.emplace("max_total_num_tokens_window", event.at("window"));
        if (!event.at("swa").is_null()) stats.emplace("max_total_num_tokens_swa", event.at("swa"));
        snapshot.scheduler_metrics = json::Value(std::move(stats));
        update_memory_load(snapshot, usage);
        SchedulerMetricsCollector metrics("model", false);
        metrics.log_stats(snapshot);
        results.emplace_back(json::Value::Object{
            {"memory", snapshot.memory}, {"metrics", json::Value(metrics.render())}});
      }
      std::cout << http_json::serialize_json(json::Value(std::move(results))); return 0;
    }
    if (argc > 1 && std::string_view(argv[1]) == "--step-counters") {
      const std::string input{std::istreambuf_iterator<char>(std::cin), {}};
      SchedulerStepCounters counters;
      json::Value::Array results;
      const auto events = json::parse(input);
      for (const auto& event : events.array()) {
        const auto action = event.at("action").string();
        if (action == "pause") counters.pause(event.at("now").number());
        else if (action == "resume") counters.resume(event.at("now").number());
        else {
          StepCounterBatch batch;
          batch.forward_iter = event.at("forward_iter").integer();
          batch.launch_ts = event.at("launch_ts").number();
          batch.is_prefill = event.at("is_prefill").boolean();
          batch.after_idle_gap = event.at("after_idle_gap").boolean();
          batch.health_check = event.at("health_check").boolean();
          batch.extend_num_tokens = event.at("extend_num_tokens").integer();
          batch.batch_size = event.at("batch_size").integer();
          counters.record_step_counters(batch, event.at("end_ts").number(),
                                       event.at("generated").integer());
        }
        LoadSnapshot snapshot;
        counters.update_load(snapshot);
        results.emplace_back(json::Value::Object{
            {"total_prefill_busy_us", json::Value(snapshot.total_prefill_busy_us)},
            {"total_prefill_uncached_tokens", json::Value(snapshot.total_prefill_uncached_tokens)},
            {"decode_moments", snapshot.decode_moments}});
      }
      std::cout << http_json::serialize_json(json::Value(std::move(results)));
      return 0;
    }
    if (argc > 1 && std::string_view(argv[1]) == "--forward-occupancy") {
      const std::string input{std::istreambuf_iterator<char>(std::cin), {}};
      SchedulerMetricsReporter reporter;
      json::Value::Array results;
      const auto events = json::parse(input);
      for (const auto& event : events.array()) {
        const auto action = event.at("action").string();
        if (action == "report")
          reporter.increment_forward_execution_seconds("decode", event.at("seconds").number());
        else if (action == "idle") reporter.reset_device_timer_window();
        else reporter.update_device_timer(event.at("now").number(), 3);
        results.emplace_back(std::isfinite(reporter.fwd_occupancy)
            ? json::Value(reporter.fwd_occupancy) : json::Value());
      }
      std::cout << http_json::serialize_json(json::Value(std::move(results)));
      return 0;
    }
    if (argc > 1 && std::string_view(argv[1]) == "--device-timer-env") {
      std::cout << (metrics_device_timer_enabled(argc > 2 ? argv[2] : nullptr) ? "true" : "false");
      return 0;
    }
    if (argc > 1 && (std::string_view(argv[1]) == "--device-timer" ||
                     std::string_view(argv[1]) == "--speculative-device-timer")) {
      struct State { bool started = false, complete = false; double seconds; };
      struct Interval final : TimingInterval {
        std::shared_ptr<State> state;
        bool ended = false, completed = false, started = false;
        explicit Interval(std::shared_ptr<State> value) : state(std::move(value)) {}
        void end() override { ended = true; }
        bool is_complete() override {
          if (!completed && ended) completed = state->complete;
          return completed;
        }
        bool is_active() override {
          if (is_complete()) return false;
          if (!started) started = state->started;
          return started;
        }
        double elapsed_seconds() const override { return state->seconds; }
      };
      std::vector<std::shared_ptr<State>> states;
      json::Value::Array reports, activity;
      DeviceTimer timer([&] {
        auto state = std::make_shared<State>(State{false, false, (states.size() + 1) * .125});
        states.push_back(state);
        return std::make_unique<Interval>(state);
      }, [&](const std::string& category, double seconds) {
        reports.emplace_back(json::Value::Array{json::Value(category), json::Value(seconds)});
      });
      if (std::string_view(argv[1]) == "--speculative-device-timer") {
        const auto phases = json::parse(std::string(std::istreambuf_iterator<char>(std::cin), {}));
        json::Value::Array callbacks;
        for (const auto& phase : phases.array()) {
          const auto category = phase.at("category").string();
          const bool enabled = phase.at("enabled").boolean();
          device_timer_ctx(enabled ? &timer : nullptr, category, [&] {
            callbacks.emplace_back(category);
            if (enabled) states.back()->complete = true;
          });
        }
        timer.report();
        std::cout << http_json::serialize_json(json::Value(json::Value::Object{
            {"callbacks", json::Value(std::move(callbacks))},
            {"reports", json::Value(std::move(reports))},
            {"created", json::Value(static_cast<std::int64_t>(states.size()))}}));
        return 0;
      }
      const int value = timer.wrap("extend", [] { return 17; });
      activity.emplace_back(timer.is_active());
      timer.wrap("decode", [&] { states[1]->complete = true; });
      require(reports.empty(), "later interval bypassed the incomplete head");
      states[0]->started = true;
      activity.emplace_back(timer.is_active());
      states[0]->complete = true;
      timer.report(); timer.report();
      activity.emplace_back(timer.is_active());
      bool exception = false, nested = false;
      try { timer.wrap("mixed", [] { throw std::runtime_error("forward"); }); }
      catch (const std::runtime_error&) { exception = true; }
      states[2]->complete = true;
      timer.report();
      try {
        timer.wrap("idle", [&] {
          states[3]->complete = true;
          timer.wrap("nested", [] {});
        });
      } catch (const std::logic_error&) { nested = true; }
      std::cout << http_json::serialize_json(json::Value(json::Value::Object{
          {"value", json::Value(std::int64_t{value})}, {"activity", json::Value(std::move(activity))},
          {"reports", json::Value(std::move(reports))}, {"exception", json::Value(exception)},
          {"nested", json::Value(nested)}, {"created", json::Value(static_cast<std::int64_t>(states.size()))}}));
      return 0;
    }
    if (argc > 1 && std::string_view(argv[1]) == "--scheduler-queue-time") {
      SchedulerMetricsReporter reporter;
      SchedulerMetricsCollector metrics("model", false);
      LoadSnapshot snapshot;
      for (const double seconds : {0., .001, .00101, 3500.}) reporter.observe_queue_time(seconds);
      snapshot.timestamp = 1.; snapshot.scheduler_histograms = reporter.histograms();
      metrics.log_stats(snapshot); metrics.log_stats(snapshot);
      const auto stale = snapshot;
      reporter.observe_queue_time(.5); reporter.observe_queue_time(3000.);
      reporter.increment_retracted_reqs(12, 3); reporter.increment_retracted_reqs(10, 5);
      reporter.increment_forward_execution_seconds("extend", .125);
      reporter.increment_forward_execution_seconds("decode", .25);
      reporter.increment_forward_execution_seconds("decode", .125);
      snapshot.timestamp = 2.; snapshot.scheduler_histograms = reporter.histograms();
      snapshot.scheduler_counters = reporter.counters();
      metrics.log_stats(snapshot); metrics.log_stats(stale);
      reporter = SchedulerMetricsReporter{};
      reporter.observe_queue_time(.005);
      snapshot.timestamp = 3.; snapshot.scheduler_histograms = reporter.histograms();
      metrics.log_stats(snapshot);
      std::cout << metrics.render(); return 0;
    }
    if (argc > 1 && std::string_view(argv[1]) == "--scheduler-stats") {
      SchedulerMetricsCollector metrics("model", false);
      auto stats = load;
      stats.scheduler_metrics = json::parse(R"({"decode_sum_seq_lens":42,"new_token_ratio":0.5,"is_cuda_graph":1,"spec_accept_length":2.5,"spec_accept_rate":0.75,"page_size":16,"num_pages":64})");
      metrics.log_stats(stats);
      // An optional gauge disappearing from the next report is reset to its
      // SchedulerStats default rather than retaining a previous value.
      stats.timestamp += 1.;
      stats.scheduler_metrics = json::parse(R"({"decode_sum_seq_lens":52,"new_token_ratio":0.25,"page_size":16,"num_pages":64})");
      metrics.log_stats(stats);
      std::cout << metrics.render(); return 0;
    }
    if (argc > 1 && std::string_view(argv[1]) == "--metrics") {
      std::cout << metric_fixture(); return 0;
    }
    if (argc > 1 && std::string_view(argv[1]) == "--scheduler-metrics") {
      SchedulerMetricsCollector metrics("model", true);
      auto changed = load;
      metrics.log_stats(changed);
      changed.num_running_reqs = 0; changed.num_waiting_reqs = 1;
      changed.running_by_priority = json::parse("{}");
      changed.waiting_by_priority = json::parse(R"({"-3":1})");
      metrics.log_stats(changed);
      std::cout << metrics.render(); return 0;
    }
    if (argc > 1 && std::string_view(argv[1]) == "--cache-window") {
      CacheHitRateWindow window;
      std::cout << '[' << window.add(10, 20, 0.) << ',' << window.add(0, 20, 1.) << ','
          << window.add(0, 0, 15.) << ',' << window.add(0, 0, 16.) << ','
          << window.add(30, 40, 20.) << ']';
      return 0;
    }
    if (argc > 1 && (std::string_view(argv[1]) == "--scheduler-time" ||
                    std::string_view(argv[1]) == "--scheduler-time-metrics")) {
      // Subsecond polls, delayed receive timestamps clamped in both
      // directions, multiple idle spans and an exact one-second boundary.
      SchedulerMetricsReporter reporter;
      reporter.start_scheduler_time_accounting(0, 100);
      SchedulerMetricsCollector metrics("model", false);
      LoadSnapshot snapshot;
      std::int64_t events[][4] = {
          {0, 200000000, 200000000, 20000100},
          {1, 300000000, 300000000, 30000100},
          {0, 250000000, 500000000, 50000100},
          {1, 900000000, 1000000000, 100000100},
          {0, 1500000000, 1200000000, 120000100},
          {0, 2100000000, 2100000000, 210000100},
          {1, 2300000000, 2300000000, 230000100},
          {1, 3200000000, 3200000000, 320000100}};
      const bool exposition = std::string_view(argv[1]) == "--scheduler-time-metrics";
      if (!exposition) std::cout << '[';
      bool first = true;
      for (const auto& event : events) {
        reporter.record_scheduler_time(event[0], event[1], event[2], event[3]);
        snapshot.timestamp = event[2] / 1e9;
        snapshot.scheduler_counters = reporter.counters();
        metrics.log_stats(snapshot);
        metrics.log_stats(snapshot);
        if (!exposition && !first) std::cout << ',';
        first = false;
        if (!exposition) std::cout << http_json::serialize_json(snapshot.scheduler_counters);
      }
      if (exposition) std::cout << metrics.render();
      else std::cout << ']';
      return 0;
    }
    if (argc > 1 && std::string_view(argv[1]) == "--scheduler-counters") {
      SchedulerMetricsReporter reporter;
      reporter.report_prefill_stats({20, 10, 0, 0, 10}, 0.);
      reporter.report_prefill_stats({15, 5, 5, 5, 0}, 1.);
      require(reporter.cache_hit_rate == 0., "prefill hit gauge excludes reprocessed work");
      require(reporter.recent_cache_hit_rate == .25, "load estimate uses windowed hit rate");
      reporter.increment_decode_tokens(13);
      reporter.increment_cuda_graph_pass(false, true);
      reporter.increment_cuda_graph_pass(true, false);
      SchedulerMetricsCollector metrics("model", false);
      LoadSnapshot snapshot;
      snapshot.timestamp = 1.;
      snapshot.scheduler_counters = reporter.counters();
      metrics.log_stats(snapshot);
      metrics.log_stats(snapshot);
      const auto previous = snapshot;
      reporter.increment_decode_tokens(2);
      snapshot.timestamp = 2.;
      snapshot.scheduler_counters = reporter.counters();
      metrics.log_stats(snapshot);
      metrics.log_stats(previous);
      std::cout << metrics.render(); return 0;
    }
    if (argc > 1 && std::string_view(argv[1]) == "--load") {
      const auto response = get_loads_response(std::span(&load, 1), 2, {},
          argc > 2 ? argv[2] : "", argc > 3 ? argv[3] : "");
      std::cout << response.body; return 0;
    }
    const char* scratch = std::getenv("TMPDIR");
    if (!scratch || !*scratch) {
      std::cout << "QVAC_GRID_TEST_SKIPPED: set TMPDIR to a scratch directory\n"; return 0;
    }
    path = std::filesystem::path(scratch) / ("qvac-grid-load-test-" + std::to_string(::getpid()));
    {
      ShmLoadSnapshotWriter writer(path);
      writer.write(load);
      require(http_json::serialize_json(read_load_snapshot(path).running_by_priority) ==
          http_json::serialize_json(load.running_by_priority), "priority metadata round trip");
      require(http_json::serialize_json(read_load_snapshot(path).decode_cuda_graph_bs) ==
          http_json::serialize_json(load.decode_cuda_graph_bs), "capture metadata round trip");
      require(http_json::serialize_json(read_load_snapshot(path).prefill_cuda_graph_bs) ==
          http_json::serialize_json(load.prefill_cuda_graph_bs), "prefill capture metadata round trip");
      require(http_json::serialize_json(read_load_snapshot(path).to_dict()) ==
          http_json::serialize_json(load.to_dict()), "snapshot round trip");
      std::jthread updates([&] { for (int i = 0; i < 100; ++i) writer.write(load); });
      for (int i = 0; i < 100; ++i)
        require(read_load_snapshot(path).num_running_reqs == 2, "concurrent snapshot read");
      updates.join();
    }
    require(load.to_dict({"core"}).object().size() == 18, "all core fields retained");
    require(!load.to_dict({"core"}).object().contains("queues"), "core filter");
    require(load.to_dict({"queues"}).object().contains("num_running_reqs"), "sections retain core");
    require(get_loads_response(std::span(&load, 1), 2, {}, "bad").status == 400, "invalid include rejected");
    require(json::parse(get_loads_response(std::span(&load, 1), 2, 9).body).at("loads").array().empty(),
        "unknown DP rank returns empty loads");
    require(metric_fixture().find("qvac_grid_") == std::string::npos, "upstream metric names");
    check_dp_ranks(load);
    TokenizerMetricsCollector metrics("model", false);
    GenerationRequest request;
    request.request_id = "request"; request.stream = true;
    metrics.register_request(request, 10.);
    GenerationResult result;
    result.request_id = request.request_id;
    result.prompt_token_ids = {1, 2}; result.output_token_ids = {3};
    metrics.observe_output(result, 10.1);
    result.output_token_ids = {3, 4, 5};
    result.finish_reason = GenerationFinishReason{GenerationFinishReasonKind::Length};
    metrics.observe_output(result, 10.3);
    const auto text = metrics.render();
    require(text.find("sglang:inter_token_latency_seconds_count{engine_type=\"unified\",model_name=\"model\"} 2") != std::string::npos,
        "batched tokens are observed separately");
    metrics.observe_output(result, 11.);
    require(metrics.render() == text, "finished state removed");
    // Pinned TokenizerManager leaves the default label empty for priority=None.
    for (const auto priority : {std::optional<std::int64_t>{}, std::optional<std::int64_t>{7}}) {
      TokenizerMetricsCollector prioritized("model", true);
      request.priority = priority;
      prioritized.register_request(request, 10.);
      prioritized.observe_output(result, 10.3);
      const auto label = priority ? "priority=\"7\"" : "priority=\"\"";
      require(prioritized.render().find(label) != std::string::npos,
          "optional request priority uses upstream tokenizer label");
    }
    // The RequestManager observer follows its actual streaming boundaries,
    // including withholding a partial stop string and releasing the finish.
    std::size_t observations = 0;
    RequestManager manager([&](const GenerationResult&) { ++observations; });
    GenerationResult initial;
    initial.request_id = "stream";
    manager.add(std::move(initial), true, [](auto) { return true; });
    RequestManager::Output output;
    output.request_id = "stream"; output.token_ids = {1};
    manager.apply(output);
    require(observations == 0, "withheld output is not observed");
    output.finish_reason = GenerationFinishReason{GenerationFinishReasonKind::Length};
    manager.apply(std::move(output));
    require(observations == 1, "terminal output is observed once");
    std::filesystem::remove(path);
    std::cout << "load snapshots, filters, metrics and output lifecycle pass\n";
    return 0;
  } catch (const std::exception& error) {
    if (!path.empty()) std::filesystem::remove(path);
    std::cerr << error.what() << '\n'; return 1;
  }
}
