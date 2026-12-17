// RequestManager: registration, abort_request semantics, output
// events (every step when streaming, every SGLANG_FORCE_STREAM_INTERVAL
// tokens otherwise, always at the finish, each carrying what changed since
// the previous event), the result wait() returns and forgets, fail_all and
// stop.

#include "qvac_grid/managers/request_manager.h"
#include "qvac_grid/managers/finish_state.h"

#include <chrono>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using qvac_grid::GenerationFinishReason;
using qvac_grid::GenerationFinishReasonKind;
using qvac_grid::GenerationResult;
using qvac_grid::RequestManager;

void expect(bool condition, const std::string& what) {
  if (!condition) throw std::runtime_error("check failed: " + what);
}

template <typename Exception, typename Function>
bool throws(Function&& function) {
  try {
    function();
  } catch (const Exception&) {
    return true;
  }
  return false;
}

GenerationResult initial(const std::string& id) {
  GenerationResult result;
  result.request_id = id;
  result.prompt_token_ids = {1, 2, 3};
  return result;
}

RequestManager::Output output(const std::string& id, std::vector<std::uint32_t> tokens,
                              bool finish = false) {
  RequestManager::Output out;
  out.request_id = id;
  out.token_ids = std::move(tokens);
  if (finish) {
    out.finish_reason.emplace();
    out.finish_reason->kind = GenerationFinishReasonKind::Length;
  }
  return out;
}

std::size_t drain(RequestManager& manager) {
  std::size_t count = 0;
  while (manager.wait_event(std::chrono::milliseconds(0))) ++count;
  return count;
}

}  // namespace

int main() {
  try {
    // Stop-prefix holds suppress the whole event and preserve every token's
    // logprob for the next chunk. Termination overrides the hold.
    {
      RequestManager manager;
      manager.add(initial("stop"), true, [](std::span<const std::uint32_t> ids) {
        return qvac_grid::check_match_stop_str_prefix(
            std::string(ids.begin(), ids.end()), std::vector<std::string>{", 1"});
      });
      for (char c : std::string(", ")) {
        auto out = output("stop", {static_cast<std::uint32_t>(c)});
        qvac_grid::GenerationEvent::TokenLogprob prob;
        prob.token_id = c;
        out.logprobs.push_back(prob);
        manager.apply(std::move(out));
        expect(drain(manager) == 0, "partial stop emits no chunk");
      }
      manager.apply(output("stop", {'6'}));
      auto event = manager.wait_event(std::chrono::milliseconds(0));
      expect(event && event->output_token_ids == std::vector<std::uint32_t>{',', ' ', '6'} &&
             event->output_logprobs.size() == 2, "held tokens and logprobs flush together");
      manager.apply(output("stop", {','}, true));
      event = manager.wait_event(std::chrono::milliseconds(0));
      expect(event && event->finish_reason, "length finish bypasses partial stop hold");
      (void)manager.wait("stop");
    }
    // Registration: an id in flight is rejected; remove() forgets it.
    {
      RequestManager manager;
      manager.add(initial("a"), false);
      expect(throws<std::invalid_argument>([&] { manager.add(initial("a"), false); }),
             "duplicate id rejected");
      manager.remove("a");
      manager.add(initial("a"), false);
      expect(manager.size() == 1, "re-added after remove");
    }
    // abort_request: unknown is false; the abort is sent once; a finished
    // request is never aborted; a failed send can be retried.
    {
      RequestManager manager;
      int sent = 0;
      const auto send = [&] { ++sent; };
      expect(!manager.abort("missing", send) && sent == 0, "unknown request");
      manager.add(initial("a"), false);
      expect(manager.abort("a", send) && manager.abort("a", send) && sent == 1, "sent once");
      manager.add(initial("b"), false);
      manager.apply(output("b", {7}, /*finish=*/true));
      expect(manager.abort("b", send) && sent == 1, "finished request not aborted");
      manager.add(initial("c"), false);
      expect(throws<std::runtime_error>([&] {
               (void)manager.abort("c", [] { throw std::runtime_error("socket"); });
             }),
             "send failure propagates");
      expect(manager.abort("c", send) && sent == 2, "abort retried after a failed send");
    }
    // A request that does not stream reports every 50 tokens and at its
    // finish, each event carrying the tokens since the previous one.
    {
      RequestManager manager;
      manager.add(initial("a"), false);
      for (std::uint32_t token = 0; token < 49; ++token) manager.apply(output("a", {token}));
      expect(drain(manager) == 0, "no event before the interval");
      manager.apply(output("a", {49}));
      auto event = manager.wait_event(std::chrono::milliseconds(0));
      expect(event && event->output_token_ids.size() == 50 &&
                 event->accumulated_token_ids.size() == 50 && !event->finish_reason,
             "event at 50 tokens");
      manager.apply(output("a", {50, 51}, /*finish=*/true));
      event = manager.wait_event(std::chrono::milliseconds(0));
      expect(event && event->output_token_ids == std::vector<std::uint32_t>({50, 51}) &&
                 event->accumulated_token_ids.size() == 52 && event->finish_reason,
             "terminal event carries the tokens since the last event");
      const auto result = manager.wait("a");
      expect(result.output_token_ids.size() == 52 && result.prompt_token_ids.size() == 3 &&
                 result.finish_reason->kind == GenerationFinishReasonKind::Length,
             "result");
      expect(throws<std::invalid_argument>([&] { (void)manager.wait("a"); }),
             "wait forgets the request");
      expect(throws<std::runtime_error>([&] { manager.apply(output("a", {1})); }),
             "output for a forgotten request");
    }
    // A streaming request reports every output; update() fills the result
    // and input logprobs replace the previous value.
    {
      RequestManager manager;
      manager.add(initial("s"), true);
      auto first = output("s", {1});
      first.logprobs = {{1, -0.5F, {}}};
      first.input_logprobs = std::vector<qvac_grid::GenerationEvent::InputTokenLogprob>(2);
      first.scheduler_epoch = 7;
      manager.apply(std::move(first), [](GenerationResult& r) {
        r.radix_prefix_tokens = 2;
        r.cached_tokens_device = 1;
        r.cached_tokens_host = 1;
      });
      auto event = manager.wait_event(std::chrono::milliseconds(0));
      expect(event && event->output_token_ids.size() == 1 && event->output_logprobs.size() == 1 &&
                 event->input_logprobs.size() == 2 && event->scheduler_epoch == 7,
             "streaming event");
      expect(event->cached_tokens_device == 1 && event->cached_tokens_host == 1,
             "stream cache tiers");
      manager.apply(output("s", {2}, /*finish=*/true));
      expect(throws<std::runtime_error>([&] { manager.apply(output("s", {3})); }),
             "output after the finish");
      event = manager.wait_event(std::chrono::milliseconds(0));
      expect(event && event->output_token_ids == std::vector<std::uint32_t>({2}) &&
                 event->output_logprobs.empty() && event->finish_reason,
             "second streaming event");
      const auto result = manager.wait("s");
      expect(result.radix_prefix_tokens == 2 && result.input_logprobs.size() == 2 &&
             result.cached_tokens_device == 1 && result.cached_tokens_host == 1 &&
             event->cached_tokens_device == 1 && event->cached_tokens_host == 1,
             "updated result retains cache tiers");
    }
    // fail_all finishes every request in flight with an Error and a
    // terminal event; wait() returns it.
    {
      RequestManager manager;
      manager.add(initial("a"), false);
      manager.add(initial("b"), true);
      manager.apply(output("b", {4}));
      (void)drain(manager);
      manager.fail_all("engine failed");
      expect(drain(manager) == 2, "terminal events for every request");
      const auto result = manager.wait("a");
      expect(result.finish_reason->kind == GenerationFinishReasonKind::Error &&
                 result.finish_reason->message == "engine failed",
             "error result");
    }
    // stop() wakes a waiter blocked on an unfinished request.
    {
      RequestManager manager;
      manager.add(initial("a"), false);
      std::thread stopper([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        manager.stop();
      });
      expect(throws<std::runtime_error>([&] { (void)manager.wait("a"); }),
             "wait after stop");
      stopper.join();
      expect(!manager.wait_event(std::chrono::milliseconds(1000)), "no event after stop");
    }
    std::cout << "component=request_manager\nstatus=pass\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
