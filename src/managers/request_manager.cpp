#include "qvac_grid/managers/request_manager.h"

#include <stdexcept>
#include <utility>

namespace qvac_grid {

void RequestManager::add(GenerationResult initial, bool stream, StopPrefixPredicate stop_prefix) {
  std::lock_guard lock(mutex_);
  std::string id = initial.request_id;
  if (states_.contains(id)) throw std::invalid_argument("duplicate request ID: " + id);
  State state;
  state.result = std::move(initial);
  state.stream = stream;
  state.stop_prefix = std::move(stop_prefix);
  states_.emplace(std::move(id), std::move(state));
}

void RequestManager::remove(std::string_view request_id) {
  std::lock_guard lock(mutex_);
  states_.erase(std::string(request_id));
}

bool RequestManager::abort(std::string_view request_id, const std::function<void()>& send) {
  const std::string id(request_id);
  {
    std::lock_guard lock(mutex_);
    const auto found = states_.find(id);
    if (found == states_.end()) return false;
    if (found->second.finished || found->second.abort_sent) return true;
    found->second.abort_sent = true;
  }
  try {
    send();
  } catch (...) {
    std::lock_guard lock(mutex_);
    if (const auto found = states_.find(id); found != states_.end())
      found->second.abort_sent = false;
    throw;
  }
  return true;
}

void RequestManager::push_event(State& state, std::uint64_t scheduler_epoch,
                                std::string plan_digest) {
  const GenerationResult& result = state.result;
  if (observer_) observer_(result);
  GenerationEvent event;
  event.request_id = result.request_id;
  event.dp_rank = result.dp_rank;
  event.retraction_count = result.retraction_count;
  event.output_token_ids.assign(
      result.output_token_ids.begin() + static_cast<std::ptrdiff_t>(state.sent_tokens),
      result.output_token_ids.end());
  event.accumulated_token_ids = result.output_token_ids;
  event.output_logprobs.assign(
      result.output_logprobs.begin() + static_cast<std::ptrdiff_t>(state.sent_logprobs),
      result.output_logprobs.end());
  event.accumulated_logprobs = result.output_logprobs;
  event.input_logprobs = result.input_logprobs;
  if (state.finished) event.finish_reason = result.finish_reason;
  event.scheduler_epoch = scheduler_epoch;
  event.cached_tokens = static_cast<std::size_t>(std::max<std::int64_t>(0, state.result.radix_prefix_tokens));
  event.cached_tokens_device = state.result.cached_tokens_device;
  event.cached_tokens_host = state.result.cached_tokens_host;
  event.cached_tokens_storage = state.result.cached_tokens_storage;
  event.storage_backend = state.result.storage_backend;
  event.plan_digest = std::move(plan_digest);
  state.sent_tokens = result.output_token_ids.size();
  state.sent_logprobs = result.output_logprobs.size();
  events_.push_back(std::move(event));
}

void RequestManager::apply(Output output, const std::function<void(GenerationResult&)>& update) {
  {
    std::lock_guard lock(mutex_);
    const auto found = states_.find(output.request_id);
    if (found == states_.end())
      throw std::runtime_error("scheduler emitted output for an unknown request");
    State& state = found->second;
    if (state.finished)
      throw std::runtime_error("scheduler emitted output after request completion");
    GenerationResult& result = state.result;
    result.output_token_ids.insert(result.output_token_ids.end(), output.token_ids.begin(),
                                   output.token_ids.end());
    result.output_logprobs.insert(result.output_logprobs.end(),
                                  std::make_move_iterator(output.logprobs.begin()),
                                  std::make_move_iterator(output.logprobs.end()));
    if (output.input_logprobs) result.input_logprobs = std::move(*output.input_logprobs);
    if (update) update(result);
    if (output.finish_reason) {
      result.finish_reason = std::move(output.finish_reason);
      state.finished = true;
    }
    // Streaming requests report every step, others every kForceStreamInterval
    // tokens, and every request when it finishes.
    const std::size_t output_len = result.output_token_ids.size();
    const bool due = state.finished || state.stream ||
                     (!output.token_ids.empty() && output_len % kForceStreamInterval == 0);
    if (!due) return;
    // Hold tokens and logprobs together. A terminal event must always pass,
    // including a length finish on a partial stop.
    if (!state.finished && state.stream && state.stop_prefix &&
        state.stop_prefix(result.output_token_ids)) return;
    push_event(state, output.scheduler_epoch, std::move(output.plan_digest));
  }
  changed_.notify_all();
}

std::optional<GenerationEvent> RequestManager::wait_event(std::chrono::milliseconds timeout) {
  if (timeout.count() < 0) throw std::invalid_argument("event timeout must be non-negative");
  std::unique_lock lock(mutex_);
  changed_.wait_for(lock, timeout, [&] { return !events_.empty() || stopped_; });
  if (events_.empty()) return std::nullopt;
  GenerationEvent event = std::move(events_.front());
  events_.pop_front();
  return event;
}

GenerationResult RequestManager::wait(std::string_view request_id) {
  const std::string id(request_id);
  std::unique_lock lock(mutex_);
  auto found = states_.find(id);
  if (found == states_.end()) throw std::invalid_argument("unknown request ID: " + id);
  changed_.wait(lock, [&] {
    found = states_.find(id);
    return found == states_.end() || found->second.finished || stopped_;
  });
  if (found == states_.end()) throw std::invalid_argument("unknown request ID: " + id);
  if (!found->second.finished) throw std::runtime_error("generation runtime stopped");
  GenerationResult result = std::move(found->second.result);
  states_.erase(found);
  return result;
}

void RequestManager::fail_all(const std::string& message) {
  {
    std::lock_guard lock(mutex_);
    for (auto& [id, state] : states_) {
      if (state.finished) continue;
      GenerationFinishReason error;
      error.kind = GenerationFinishReasonKind::Error;
      error.message = message;
      state.result.finish_reason = std::move(error);
      state.finished = true;
      push_event(state, 0, {});
    }
  }
  changed_.notify_all();
}

void RequestManager::stop() {
  {
    std::lock_guard lock(mutex_);
    stopped_ = true;
  }
  changed_.notify_all();
}

std::size_t RequestManager::size() const {
  std::lock_guard lock(mutex_);
  return states_.size();
}

}  // namespace qvac_grid
