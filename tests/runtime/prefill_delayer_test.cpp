// PrefillDelayer: the negotiation outcomes, the single-pass executor and the
// recent prefill batch size tracker.
#include "qvac_grid/managers/ingress_activity.h"
#include "qvac_grid/scheduler/prefill_delayer.h"

#include <filesystem>
#include <iostream>
#include <limits>
#include <unistd.h>

namespace {
using qvac_grid::IngressActivity;
using qvac_grid::PrefillDelayer;
using qvac_grid::PrefillDelayerConfig;
using qvac_grid::PrefillDelayerSinglePass;
using qvac_grid::RecentPrefillBatchSizeTracker;
using Reason = PrefillDelayer::Reason;
using Estimation = PrefillDelayer::Estimation;
using Row = PrefillDelayer::Row;

int failures = 0;
void expect(bool ok, const char* what) {
  if (!ok) {
    std::cerr << "FAIL " << what << '\n';
    ++failures;
  }
}
template <class F> bool throws(F&& call) {
  try { call(); } catch (const std::invalid_argument&) { return true; }
  return false;
}

// A delayer whose gather answers with `rows`, this rank's row first.
struct Ranks {
  std::vector<Row> peers;
  Row sent{};
  int gathers = 0;
  PrefillDelayer make(PrefillDelayerConfig config) {
    return PrefillDelayer(std::move(config), [this](const Row& local) {
      sent = local;
      ++gathers;
      std::vector<Row> rows{local};
      rows.insert(rows.end(), peers.begin(), peers.end());
      return rows;
    });
  }
};

void tracker() {
  RecentPrefillBatchSizeTracker recent(4);
  expect(recent.observe_attempt(100) == 100, "tracker first");
  for (const auto attempted : {2, 1, 2}) expect(recent.observe_attempt(attempted) == 100, "tracker holds peak");
  expect(recent.observe_attempt(2) == 2, "tracker peak expires after the window");
  expect(throws([] { RecentPrefillBatchSizeTracker zero(0); }), "tracker rejects an empty window");
  RecentPrefillBatchSizeTracker empty(4);
  expect(throws([&] { empty.observe_attempt(0); }), "tracker rejects an empty attempt");
  expect(empty.max_prefill_bs() == 0, "tracker stays empty");
}

void mixed_delays_then_times_out() {
  Ranks ranks{.peers = {Row{0, 0, 0, 0, 0, 0, 0}}};
  auto delayer = ranks.make({.max_delay_passes = 3, .num_dp_ranks = 2, .attn_dp_enabled = true});
  auto out = delayer.negotiate_should_allow_prefill(true, 0.5);
  expect(!out.allow && out.reason == Reason::kDelay && out.input_estimation == Estimation::kMixed &&
         out.next_state && out.next_state->delayed_count == 1 && out.num_prefillable == 1,
         "mixed delays");
  out = delayer.negotiate_should_allow_prefill(true, 0.5);
  expect(!out.allow && delayer.state() && delayer.state()->delayed_count == 2, "mixed delays again");
  out = delayer.negotiate_should_allow_prefill(true, 0.5);
  expect(out.allow && out.reason == Reason::kWaitTimeout && !delayer.state() &&
         out.wait_forward_passes == 2, "mixed times out at the pass limit");
}

void peers_join() {
  Ranks ranks{.peers = {Row{0, 0, 0, 0, 0, 0, 0}}};
  auto delayer = ranks.make({.num_dp_ranks = 2, .attn_dp_enabled = true});
  expect(!delayer.negotiate_should_allow_prefill(true, 0.5).allow, "lone rank waits");
  ranks.peers = {Row{1, 0, 0, 0, 0, 0, 0}};
  const auto out = delayer.negotiate_should_allow_prefill(true, 0.5);
  expect(out.allow && out.reason == Reason::kWaitSuccess && out.input_estimation == Estimation::kAll &&
         out.wait_forward_passes == 1 && !delayer.state(), "all ranks prefillable releases the wait");
  const auto again = delayer.negotiate_should_allow_prefill(true, 0.5);
  expect(again.allow && again.reason == Reason::kNoWait, "no wait without a previous delay");
  ranks.peers = {Row{0, 0, 0, 0, 0, 0, 0}};
  const auto none = delayer.negotiate_should_allow_prefill(false, 0.5);
  expect(none.allow && none.reason == Reason::kNone && none.input_estimation == Estimation::kNone,
         "no prefillable rank allows");
}

void token_watermark() {
  Ranks ranks{.peers = {Row{0, 0, 0, 0, 0, 0, 0}}};
  auto delayer = ranks.make({.token_usage_low_watermark = 0.3, .num_dp_ranks = 2, .attn_dp_enabled = true});
  auto out = delayer.negotiate_should_allow_prefill(true, 0.1);
  expect(out.allow && out.reason == Reason::kTokenWatermark && ranks.sent[1] == 1 &&
         out.num_token_watermark_force_allow == 1, "low usage releases a mixed prefill");
  out = delayer.negotiate_should_allow_prefill(true, 0.9);
  expect(!out.allow && ranks.sent[1] == 0, "usage above the watermark delays");
  out = delayer.negotiate_should_allow_prefill(false, 0.1);
  expect(ranks.sent[1] == 0, "a rank that cannot prefill does not force");
}

void slot_trigger() {
  // Every rank prefillable; 20 slots, 15 running, recent prefill batch 10.
  Ranks ranks{.peers = {Row{1, 0, 15, 10, 2, 0, 0}}};
  auto delayer = ranks.make({.max_delay_passes = 3, .num_dp_ranks = 2, .attn_dp_enabled = true});
  auto out = delayer.negotiate_should_allow_prefill(true, 0.9, 15, 10, 20, 2);
  expect(out.allow && out.reason == Reason::kNoWait, "the first slot trigger is skipped");
  out = delayer.negotiate_should_allow_prefill(true, 0.9, 15, 10, 20, 2);
  expect(!out.allow && out.reason == Reason::kDelay && out.input_estimation == Estimation::kAll,
         "the slot trigger delays");
  out = delayer.negotiate_should_allow_prefill(true, 0.9, 15, 10, 20, 2);
  expect(!out.allow, "the slot trigger delays again");
  out = delayer.negotiate_should_allow_prefill(true, 0.9, 15, 10, 20, 2);
  expect(out.allow && out.reason == Reason::kWaitTimeout, "the slot trigger times out");
  // Without attention DP the running limit is shared by the ranks.
  Ranks shared{.peers = {}};
  auto local = shared.make({.max_delay_passes = 3, .num_dp_ranks = 4, .attn_dp_enabled = false});
  (void)local.negotiate_should_allow_prefill(true, 0.9, 4, 2, 20, 1);
  out = local.negotiate_should_allow_prefill(true, 0.9, 4, 2, 20, 1);
  expect(!out.allow, "ceil(20 / 4) - 4 < 2 delays");
  out = local.negotiate_should_allow_prefill(true, 0.9, 3, 2, 20, 1);
  expect(out.allow && out.reason == Reason::kWaitSuccess, "ceil(20 / 4) - 3 >= 2 releases");
}

void queue_timeout_follows_gathered_flag() {
  for (const bool local_expired : {false, true}) {
    for (const bool gathered_expired : {false, true}) {
      Row sent{};
      PrefillDelayer delayer(
          {.max_delay_passes = 100, .queue_min_ratio = 0.5, .max_delay_ms = 500,
           .prefill_max_requests = 4, .num_dp_ranks = 1, .attn_dp_enabled = false},
          [&](const Row& local) {
            sent = local;
            return std::vector<Row>{Row{1, 0, 8, 4, 1, gathered_expired, 0}};
          });
      // Past its first slot trigger.
      (void)delayer.negotiate_should_allow_prefill(true, 0.8, 128, 4, 128, 1);
      const auto now = PrefillDelayer::Clock::now();
      const PrefillDelayer::State previous{
          1, local_expired ? now - std::chrono::hours(1) : now};
      const auto out = delayer.negotiate_should_allow_prefill_pure(
          previous, true, 0.8, 8, 4, 128, 1, now);
      expect(out.allow == gathered_expired, "the queue trigger follows the gathered timeout");
      expect((sent[5] != 0) == local_expired, "the local timeout is reported");
    }
  }
}

void wall_clock_cap() {
  // A wait for peers ends at the cap whichever shard's clock reaches it.
  for (const bool local_expired : {false, true}) {
    for (const bool peer_expired : {false, true}) {
      Row sent{};
      PrefillDelayer delayer(
          {.max_delay_passes = 100, .max_wait_ms = 10.0, .num_dp_ranks = 2, .attn_dp_enabled = true},
          [&](const Row& local) {
            sent = local;
            return std::vector<Row>{local, Row{0, 0, 0, 0, 0, 0, peer_expired}};
          });
      const auto now = PrefillDelayer::Clock::now();
      const PrefillDelayer::State waiting{
          1, local_expired ? now - std::chrono::milliseconds(11) : now - std::chrono::milliseconds(9)};
      auto out = delayer.negotiate_should_allow_prefill_pure(waiting, true, 0.8, 1, 1, 8, 1, now);
      expect((sent[6] != 0) == local_expired, "the local wait timeout is reported");
      expect(out.allow == (local_expired || peer_expired) &&
             out.reason == (out.allow ? Reason::kWaitTimeout : Reason::kDelay),
             "a wait for peers ends at the wall-clock cap");
      out = delayer.negotiate_should_allow_prefill_pure({}, true, 0.8, 1, 1, 8, 1, now);
      expect(sent[6] == 0 && (peer_expired || !out.allow), "a new wait has not expired");
    }
  }
  // The slot trigger is capped as well; the queue trigger keeps its own cap.
  Row peer{1, 0, 15, 10, 2, 0, 1};
  const auto gather = [&](const Row& local) { return std::vector<Row>{local, peer}; };
  const auto now = PrefillDelayer::Clock::now();
  const PrefillDelayer::State waiting{1, now};
  PrefillDelayer slot({.max_delay_passes = 100, .max_wait_ms = 10.0, .num_dp_ranks = 2,
                       .attn_dp_enabled = true}, gather);
  (void)slot.negotiate_should_allow_prefill(true, 0.9, 15, 10, 20, 2);
  auto out = slot.negotiate_should_allow_prefill_pure(waiting, true, 0.9, 15, 10, 20, 2, now);
  expect(out.allow && out.reason == Reason::kWaitTimeout, "the slot trigger ends at the cap");
  peer = Row{1, 0, 8, 4, 1, 0, 1};
  PrefillDelayer queue({.max_delay_passes = 100, .queue_min_ratio = 0.5, .max_wait_ms = 10.0,
                        .prefill_max_requests = 4, .num_dp_ranks = 2, .attn_dp_enabled = true}, gather);
  (void)queue.negotiate_should_allow_prefill(true, 0.8, 8, 4, 128, 1);
  out = queue.negotiate_should_allow_prefill_pure(waiting, true, 0.8, 8, 4, 128, 1, now);
  expect(!out.allow, "the queue trigger is not ended by the wait cap");
}

void lone_wait_ends_sooner() {
  using std::chrono::milliseconds;
  Row second{0, 0, 0, 0, 0, 0, 0}, third{0, 0, 0, 0, 0, 0, 0};
  PrefillDelayer delayer({.max_delay_passes = 1000, .max_wait_ms = 30.0, .lone_wait_ms = 8.0,
                          .num_dp_ranks = 3, .attn_dp_enabled = true},
                         [&](const Row& local) { return std::vector<Row>{local, second, third}; });
  const auto start = PrefillDelayer::Clock::now();
  const auto pass = [&](const std::optional<PrefillDelayer::State>& state, int ms) {
    return delayer.negotiate_should_allow_prefill_pure(state, true, 0.8, 0, 1, 8, 1, start + milliseconds(ms));
  };
  auto out = pass({}, 0);
  expect(!out.allow, "a lone request waits first");
  expect(!pass(out.next_state, 7).allow, "a lone request waits for its own cap");
  expect(pass(out.next_state, 8).reason == Reason::kWaitTimeout, "a lone request starts at its cap");
  second[0] = 1;
  expect(!pass(out.next_state, 9).allow, "a rank that joined during a slow pass ends the lone cap");
  out = pass(out.next_state, 4);
  expect(!out.allow && out.next_state->num_prefillable == 2, "a joining rank is counted");
  expect(!pass(out.next_state, 29).allow, "a joined wait outlasts the lone cap");
  expect(pass(out.next_state, 30).reason == Reason::kWaitTimeout, "the wait cap still holds");
  third[0] = 1;
  expect(pass(out.next_state, 9).reason == Reason::kWaitSuccess, "every rank ready starts at once");
}

void lone_wait_follows_ingress() {
  using std::chrono::milliseconds;
  const auto start = PrefillDelayer::Clock::now();
  std::optional<int> quiet_ms;  // empty: a request is still on its way
  PrefillDelayer delayer({.max_delay_passes = 1000, .max_wait_ms = 30.0, .lone_wait_ms = 2.0,
                          .ingress_quiet_since = [&](PrefillDelayer::Clock::time_point now) {
                            return quiet_ms ? start + milliseconds(*quiet_ms) : now;
                          },
                          .num_dp_ranks = 2, .attn_dp_enabled = true},
                         [&](const Row& local) { return std::vector<Row>{local, Row{}}; });
  const auto pass = [&](const std::optional<PrefillDelayer::State>& state, int ms) {
    return delayer.negotiate_should_allow_prefill_pure(state, true, 0.8, 0, 1, 8, 1, start + milliseconds(ms));
  };
  const auto waiting = pass({}, 0).next_state;
  expect(!pass(waiting, 20).allow, "a lone request waits while another is on its way");
  expect(pass(waiting, 30).reason == Reason::kWaitTimeout, "the wait cap holds while requests keep coming");
  quiet_ms = 10;
  expect(!pass(waiting, 11).allow, "the lone wait restarts at the last hand-over");
  expect(pass(waiting, 12).reason == Reason::kWaitTimeout, "a quiet server ends the lone wait");
  quiet_ms = -50;
  expect(!pass(waiting, 1).allow && pass(waiting, 2).allow, "earlier traffic does not shorten the lone wait");
}

void ingress_activity() {
  const auto path = std::filesystem::temp_directory_path() /
                    ("qvac-grid-ingress-" + std::to_string(::getpid()));
  const auto now = PrefillDelayer::Clock::now();
  expect(!IngressActivity::open(path), "a missing page opens as none");
  {
    const auto server = IngressActivity::create(path);
    const auto scheduler = IngressActivity::open(path);
    expect(scheduler && scheduler->quiet_since(now) < now, "a new page is quiet");
    IngressActivity::Pending first(server), second(server);
    IngressActivity::Pending moved = std::move(first);
    first.release();
    expect(scheduler->quiet_since(now) == now, "an accepted request is on its way");
    moved.release();
    moved.release();
    expect(scheduler->quiet_since(now) == now, "each request is counted once");
    second.release();
    const auto quiet = scheduler->quiet_since(now + std::chrono::hours(1));
    expect(quiet >= now && quiet <= PrefillDelayer::Clock::now(), "the last hand-over is timed");
  }
  expect(!std::filesystem::exists(path), "the server removes its page");
}

void single_pass() {
  RecentPrefillBatchSizeTracker recent(4);
  expect(recent.observe_attempt(10) == 10, "tracker seed");
  Ranks ranks{.peers = {Row{0, 0, 0, 0, 0, 0, 0}}};
  auto delayer = ranks.make({.max_delay_passes = 100, .num_dp_ranks = 1, .attn_dp_enabled = true});
  for (int pass = 0; pass < 4; ++pass) {
    PrefillDelayerSinglePass executor(delayer, 0.9);
    const auto before = ranks.gathers;
    expect(!executor.negotiate_should_allow_prefill(true, 15, recent.max_prefill_bs(), 20, 2),
           "a mixed pass rejects");
    expect(!executor.negotiate_should_allow_prefill(true, 15, recent.max_prefill_bs(), 20, 2) &&
           ranks.gathers == before + 1, "one negotiation per pass");
    const auto attempted = executor.finalize(0);
    expect(attempted == 2 && ranks.gathers == before + 1, "a rejected attempt estimates its batch");
    recent.observe_attempt(attempted);
  }
  expect(recent.max_prefill_bs() == 2, "rejected attempts advance the window");
  PrefillDelayerSinglePass idle(delayer, 0.9);
  const auto before = ranks.gathers;
  expect(idle.finalize(0) == 0 && ranks.gathers == before + 1 && ranks.sent[0] == 0,
         "a pass without an attempt reports a rank that cannot prefill");
  PrefillDelayerSinglePass admitted(delayer, 0.9);
  (void)admitted.negotiate_should_allow_prefill(true, 19, 0, 20, 7);
  expect(admitted.finalize(3) == 3, "an admitted batch reports its size");
}
}  // namespace

int main() {
  tracker();
  mixed_delays_then_times_out();
  peers_join();
  token_watermark();
  slot_trigger();
  queue_timeout_follows_gathered_flag();
  wall_clock_cap();
  lone_wait_ends_sooner();
  lone_wait_follows_ingress();
  ingress_activity();
  single_pass();
  if (failures) return 1;
  std::cout << "prefill delayer: ok\n";
  return 0;
}
