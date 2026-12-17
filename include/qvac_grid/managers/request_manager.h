#pragma once

// The requests a runtime is serving: one entry per request in flight, aborts,
// the output events of each batch, and the finished result a waiting caller
// receives. Every runtime keeps its requests here; it only forwards
// submissions and aborts to its scheduler and feeds the scheduler's outputs
// back.

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "qvac_grid/managers/io_struct.h"

namespace qvac_grid {

class RequestManager final {
 public:
  // SGLANG_FORCE_STREAM_INTERVAL: a request that does not stream still
  // reports its output every this many tokens.
  static constexpr std::size_t kForceStreamInterval = 50;
  // Installed before ingestion starts; sees the same accepted outputs as
  // TokenizerManager metrics, including non-streaming interval boundaries.
  using OutputObserver = std::function<void(const GenerationResult&)>;
  explicit RequestManager(OutputObserver observer = {}) : observer_(std::move(observer)) {}

  // One scheduler output for a request (a BatchTokenIDOutput row).
  struct Output {
    std::string request_id;
    std::vector<std::uint32_t> token_ids;  // tokens new in this output
    std::vector<GenerationEvent::TokenLogprob> logprobs;  // their logprobs
    // Prompt logprobs so far (replaces the previous value when set).
    std::optional<std::vector<GenerationEvent::InputTokenLogprob>> input_logprobs;
    std::optional<GenerationFinishReason> finish_reason;
    std::uint64_t scheduler_epoch = 0;
    std::string plan_digest;
  };

  // Registers a request before it reaches the scheduler; `initial` holds its
  // id, prompt and any runtime-specific starting fields. Throws
  // std::invalid_argument for an id already in flight.
  using StopPrefixPredicate = std::function<bool(std::span<const std::uint32_t>)>;
  // Optional check_match_stop_str_prefix, evaluated only for unfinished streams.
  void add(GenerationResult initial, bool stream, StopPrefixPredicate stop_prefix = {});
  // Forgets a request whose submission failed.
  void remove(std::string_view request_id);

  // abort_request: false for an unknown request. Otherwise true, calling
  // `send` (which forwards the abort to the scheduler) at most once and
  // never for a finished request; if `send` throws, a later abort retries.
  bool abort(std::string_view request_id, const std::function<void()>& send);

  // Applies one output to its request: appends the output, lets `update` fill
  // runtime-specific result fields, records the finish, and queues an event
  // when the request streams, every kForceStreamInterval tokens otherwise, and
  // when it finishes. An event carries the tokens and logprobs since the
  // request's previous event. Throws std::runtime_error for an unknown or
  // finished request.
  void apply(Output output, const std::function<void(GenerationResult&)>& update = {});

  // The next queued event, or nullopt after `timeout` or once stopped.
  [[nodiscard]] std::optional<GenerationEvent> wait_event(std::chrono::milliseconds timeout);
  // Blocks until the request finishes, then returns its result and forgets
  // it. Throws std::invalid_argument for an unknown request and
  // std::runtime_error if the manager stops first.
  [[nodiscard]] GenerationResult wait(std::string_view request_id);

  // Finishes every request in flight with an Error finish carrying
  // `message`, and queues its terminal event.
  void fail_all(const std::string& message);
  // Wakes every waiter; wait() on an unfinished request then throws.
  void stop();

  [[nodiscard]] std::size_t size() const;

 private:
  struct State {
    GenerationResult result;
    bool stream = false;
    StopPrefixPredicate stop_prefix;
    bool finished = false;
    bool abort_sent = false;
    std::size_t sent_tokens = 0;    // output tokens already in an event
    std::size_t sent_logprobs = 0;  // output logprobs already in an event
  };

  void push_event(State& state, std::uint64_t scheduler_epoch, std::string plan_digest);

  OutputObserver observer_;
  mutable std::mutex mutex_;
  std::condition_variable changed_;
  std::unordered_map<std::string, State> states_;
  std::deque<GenerationEvent> events_;
  bool stopped_ = false;
};

}  // namespace qvac_grid
