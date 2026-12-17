#include "qvac_grid/constrained/grammar_manager.h"

#include <algorithm>
#include <thread>

namespace qvac_grid {
namespace {
void abort_grammar(const ReqPtr& req, std::string message) {
  req->finished_reason = FinishReason{FinishReason::Kind::kAbort, std::move(message), {}, 400};
}
std::unique_ptr<TokenConstraint> consume_value(
    const ReqPtr& req, const GrammarKey& key, const GrammarValue& value) {
  if (value.invalid) {
    abort_grammar(req, "Failed to compile " + key.first + " grammar: " + value.invalid->error_message);
    return {};
  }
  return value.grammar->copy();
}
// Python-style repr for the req.grammar_key timeout diagnostic.
std::string python_repr(std::string_view value) {
  const char quote = value.find('\'') != std::string_view::npos &&
                     value.find('"') == std::string_view::npos ? '"' : '\'';
  std::string out(1, quote);
  constexpr char hex[] = "0123456789abcdef";
  for (const unsigned char c : value) {
    if (c == quote || c == '\\') { out += '\\'; out += c; }
    else if (c == '\n') out += "\\n";
    else if (c == '\r') out += "\\r";
    else if (c == '\t') out += "\\t";
    else if (c < 32 || c == 127) {
      out += "\\x"; out += hex[c >> 4]; out += hex[c & 15];
    }
    else out += c;
  }
  return out + quote;
}
} // namespace

void merge_grammar_states(std::vector<std::uint8_t>& local,
                          std::span<const std::uint8_t> peer) {
  if (local.size() != peer.size())
    throw std::runtime_error("grammar queue length differs across TP ranks");
  for (std::size_t i = 0; i < local.size(); ++i)
    local[i] = ((local[i] & peer[i]) & 1) | ((local[i] | peer[i]) & 2);
}

GrammarManager::GrammarManager(BaseGrammarBackend& backend,
                               std::chrono::duration<double> poll_interval,
                               std::size_t max_poll_iterations)
    : grammar_backend_(backend), poll_interval_(poll_interval),
      max_poll_iterations_(max_poll_iterations) {}

bool GrammarManager::process_req_with_grammar(const ReqPtr& req, std::string_view kind,
                                             std::string_view payload,
                                             std::unique_ptr<TokenConstraint>& grammar) {
  if (kind.empty()) return false;
  grammar.reset();
  GrammarKey key{kind == "json_schema" ? "json" : kind == "grammar" ? "ebnf" : kind,
                 std::string(payload)};
  auto lookup = grammar_backend_.get_cached_or_future_value(key);
  if (lookup.cache_hit) {
    grammar = consume_value(req, key, lookup.value);
    return false;
  }
  grammar_queue_.reserve(grammar_queue_.size() + 1);
  move_requests({req}, requests_);
  grammar_queue_.push_back({req, std::move(key), std::move(lookup.future), 0});
  return true;
}

std::vector<GrammarManager::ReadyRequest> GrammarManager::get_ready_grammar_requests() {
  std::vector<std::uint8_t> states(grammar_queue_.size(), 0);
  const auto start = std::chrono::steady_clock::now();
  do {
    for (std::size_t i = 0; i < grammar_queue_.size(); ++i) {
      const auto& entry = grammar_queue_[i];
      if (entry.req->finished() ||
          entry.grammar.ready())
        states[i] = 1;
    }
    if (std::all_of(states.begin(), states.end(), [](auto state) { return state == 1; }) ||
        std::chrono::steady_clock::now() - start >= poll_interval_) break;
    std::this_thread::sleep_for(poll_interval_ / 10);
  } while (true);
  for (std::size_t i = 0; i < states.size(); ++i)
    if (!states[i] && ++grammar_queue_[i].grammar_wait_ct >= max_poll_iterations_)
      states[i] = 2;
  if (sync_) sync_(states);

  std::vector<ReadyRequest> ready;
  std::vector<Entry> pending;
  // Consume ready first, then timed-out requests; preserve queue index order
  // within each set on every TP rank.
  for (const auto bit : {1u, 2u}) {
    for (std::size_t i = 0; i < states.size(); ++i) {
      if (!(states[i] & bit) || (bit == 2 && (states[i] & 1))) continue;
      auto& entry = grammar_queue_[i];
      ReadyRequest result{entry.req, {}};
      if (!entry.req->finished()) {
        if (bit == 2) {
          entry.grammar.cancel();
          // The poll budget includes executor queueing; a timeout does not
          // prove that the grammar itself is invalid.
          abort_grammar(entry.req, "Grammar preprocessing timed out: req.grammar_key=(" +
              python_repr(entry.grammar_key.first) + ", " + python_repr(entry.grammar_key.second) + ")");
        } else {
          GrammarValue value;
          try { value = entry.grammar.get(); }
          catch (const std::exception& error) {
            value.invalid = InvalidGrammarObject{"Grammar compilation failed: " + std::string(error.what())};
          }
          grammar_backend_.set_cache(entry.grammar_key, value);
          result.grammar = consume_value(entry.req, entry.grammar_key, value);
        }
      }
      ready.push_back(std::move(result));
    }
  }
  for (std::size_t i = 0; i < states.size(); ++i)
    if (!states[i]) pending.push_back(std::move(grammar_queue_[i]));
  grammar_queue_ = std::move(pending);
  return ready;
}

void GrammarManager::abort_requests(std::string_view rid, bool abort_all) {
  for (auto& entry : grammar_queue_)
    if (abort_all || entry.req->rid.starts_with(rid)) {
      entry.grammar.cancel();
      abort_grammar(entry.req, "Aborted by AbortReq.");
    }
}
void GrammarManager::clear() { grammar_backend_.reset(); }

} // namespace qvac_grid
