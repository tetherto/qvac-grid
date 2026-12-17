// GrammarManager and BaseGrammarBackend lifecycle without a model,
// compiler package or GPU. A blocked compiler proves ingestion is asynchronous.
#include "qvac_grid/constrained/grammar_manager.h"
#include "qvac_grid/utils/json.h"

#include <atomic>
#include <iostream>
#include <stdexcept>

namespace {
using namespace qvac_grid;
using namespace std::chrono_literals;
void require(bool value, const char* message) {
  if (!value) throw std::runtime_error(message);
}
class Grammar final : public TokenConstraint {
public:
  std::unique_ptr<TokenConstraint> copy() const override { return std::make_unique<Grammar>(); }
  void accept(std::uint32_t) override { advanced = true; }
  bool completed() const override { return advanced; }
  bool terminated() const override { return false; }
  void fill_bitmask_cpu(at::Tensor&) override {}
  bool accept_speculative(std::uint32_t token) override { accept(token); return true; }
  void rollback_speculative(std::uint32_t) override { advanced = false; }
  bool advanced = false;
};
ReqPtr request(std::string rid) {
  return std::make_shared<Req>(std::move(rid), std::vector<SchedulerTokenId>{1}, 1);
}
std::vector<GrammarManager::ReadyRequest> drain(GrammarManager& manager) {
  const auto deadline = std::chrono::steady_clock::now() + 5s;
  while (std::chrono::steady_clock::now() < deadline) {
    auto ready = manager.get_ready_grammar_requests();
    if (!ready.empty()) return ready;
  }
  throw std::runtime_error("compiler did not finish");
}
void emit(std::string_view name, const std::vector<GrammarManager::ReadyRequest>& ready,
          std::size_t remaining) {
  std::cout << "{\"name\":" << json::quote_string(name) << ",\"ready\":[";
  bool first = true;
  for (const auto& result : ready) {
    if (!first) std::cout << ',';
    first = false;
    const auto& finish = result.req->finished_reason;
    std::cout << "{\"rid\":" << json::quote_string(result.req->rid)
              << ",\"status\":" << (finish ? finish->status_code.value_or(400) : 0)
              << ",\"error\":" << json::quote_string(finish ? finish->message : "") << '}';
  }
  std::cout << "],\"remaining\":" << remaining << "}\n";
}
void emit(std::string_view name, const ReqPtr& req, std::size_t remaining) {
  std::vector<GrammarManager::ReadyRequest> ready;
  ready.push_back({req, {}});
  emit(name, ready, remaining);
}

void lifecycle() {
  // Release blocked work on every exit path before backend destruction joins.
  std::promise<void> permit;
  auto allowed = permit.get_future().share();
  std::promise<void> started;
  auto running = started.get_future();
  std::atomic<int> calls = 0;
  BaseGrammarBackend backend([&](const GrammarKey& key) -> std::unique_ptr<TokenConstraint> {
    ++calls;
    if (key.second == "slow") { started.set_value(); allowed.wait(); }
    if (key.second == "invalid") throw std::runtime_error("bad regex");
    return std::make_unique<Grammar>();
  });
  struct Release { std::promise<void>& p; ~Release() { p.set_value(); } } release{permit};
  GrammarManager manager(backend, 1ms);
  std::unique_ptr<TokenConstraint> grammar;
  const auto slow = request("slow");
  require(manager.process_req_with_grammar(slow, "regex", "slow", grammar), "miss must enter queue");
  require(!grammar, "miss compiled synchronously");
  require(running.wait_for(5s) == std::future_status::ready, "background compiler did not start");
  require(!manager.process_req_with_grammar(request("plain"), "", "", grammar), "plain request queued");
  require(manager.get_ready_grammar_requests().empty(), "blocked compiler became ready");
  require(manager.process_req_with_grammar(request("fast"), "regex", "fast", grammar), "fast miss not queued");
  auto ready = drain(manager);
  require(ready.size() == 1 && ready[0].req->rid == "fast", "head-of-line grammar blocking");
  emit("out_of_order", ready, manager.size());
  ready[0].grammar->accept(3);
  const auto cached = request("cached");
  require(!manager.process_req_with_grammar(cached, "regex", "fast", grammar), "cache hit queued");
  require(grammar && !grammar->completed(), "cache shared an advanced matcher");
  emit("cache_hit", cached, manager.size());
  require(manager.process_req_with_grammar(request("invalid"), "regex", "invalid", grammar), "invalid miss not queued");
  ready = drain(manager);
  require(ready[0].req->finished_reason->message == "Failed to compile regex grammar: bad regex", "compile diagnostic");
  emit("invalid", ready, manager.size());
  const auto bad_hit = request("invalid-hit");
  require(!manager.process_req_with_grammar(bad_hit, "regex", "invalid", grammar), "invalid cache hit queued");
  emit("invalid_hit", bad_hit, manager.size());
  manager.abort_requests("sl", false);
  ready = drain(manager);
  require(ready.size() == 1 && ready[0].req == slow && slow->finished(), "prefix abort missed grammar queue");
  emit("abort", ready, manager.size());
  require(!manager.has_waiting_grammars(), "aborted request retained");
  manager.clear();
  require(manager.process_req_with_grammar(request("after-clear"), "regex", "fast", grammar), "flush retained grammar cache");
  ready = drain(manager);
  emit("reset", ready, manager.size());
  // Both raw and JSON-escaped NULs are rejected before XGrammar.
  const int before = calls;
  require(manager.process_req_with_grammar(request("nul"), "json_schema", R"({"pattern":"\u0000"})", grammar), "NUL miss not queued");
  ready = drain(manager);
  require(calls == before, "NUL reached compiler");
  emit("nul", ready, manager.size());
}

void timeout() {
  std::promise<void> permit;
  auto allowed = permit.get_future().share();
  BaseGrammarBackend backend([allowed](const GrammarKey&) {
    allowed.wait(); return std::make_unique<Grammar>();
  });
  struct Release { std::promise<void>& p; ~Release() { p.set_value(); } } release{permit};
  GrammarManager manager(backend, 0s, 1);
  std::unique_ptr<TokenConstraint> grammar;
  require(manager.process_req_with_grammar(request("timeout"), "grammar", "slow", grammar), "timeout miss not queued");
  auto ready = manager.get_ready_grammar_requests();
  require(ready.size() == 1 && ready[0].req->finished(), "max polls not enforced");
  emit("timeout", ready, manager.size());
  const auto cached = request("timeout-hit");
  require(manager.process_req_with_grammar(cached, "grammar", "slow", grammar), "timeout poisoned cache");
  require(!cached->finished() && !grammar, "timeout retry did not enter compilation queue");
  emit("timeout_hit", cached, manager.size());
}

void rank_states() {
  for (std::uint8_t a = 0; a < 4; ++a)
    for (std::uint8_t b = 0; b < 4; ++b) {
      std::vector<std::uint8_t> local{a}, peer{b};
      merge_grammar_states(local, peer);
      require(local[0] == (((a & 1) && (b & 1) ? 1 : 0) | ((a | b) & 2)), "TP ready/failed reduction");
    }
  bool rejected = false;
  std::vector<std::uint8_t> local{1};
  try { merge_grammar_states(local, {}); } catch (const std::runtime_error&) { rejected = true; }
  require(rejected, "TP queue length mismatch accepted");
}

void retired_owner_lifetime() {
  BaseGrammarBackend backend([](const GrammarKey&) {
    return std::make_unique<Grammar>();
  });
  GrammarManager manager(backend, 1ms);
  std::unique_ptr<TokenConstraint> grammar;
  auto req = request("retired");
  const std::weak_ptr<Req> lifetime = req;
  require(manager.process_req_with_grammar(req, "regex", "retired", grammar),
          "lifetime request did not enter grammar queue");
  auto ready = drain(manager);
  require(ready.size() == 1 && ready[0].req == req, "wrong ready grammar");
  Scheduler scheduler(SchedulerConfig{});
  require(scheduler.submit(req), "ready grammar did not transfer to scheduler");
  (void)scheduler.abort_request(req->rid);
  (void)scheduler.waiting_queue();
  ready.clear();
  req.reset();
  require(!manager.has_waiting_grammars(), "retired grammar remains pending");
  require(lifetime.expired(), "idle grammar owner retained a retired request");
}
} // namespace

int main() {
  try { lifecycle(); timeout(); rank_states(); retired_owner_lifetime(); return 0; }
  catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
