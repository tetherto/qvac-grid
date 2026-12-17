#pragma once

#include "qvac_grid/constrained/base_grammar_backend.h"
#include "qvac_grid/scheduler/scheduler.h"

#include <chrono>
#include <functional>
#include <span>

namespace qvac_grid {

// One byte per request: bit 0 ready (intersection), bit 1 failed (union).
using GrammarSync = std::function<void(std::vector<std::uint8_t>&)>;
void merge_grammar_states(std::vector<std::uint8_t>& local,
                          std::span<const std::uint8_t> peer);

class GrammarManager {
public:
  struct ReadyRequest {
    ReqPtr req;
    std::unique_ptr<TokenConstraint> grammar;
  };
  explicit GrammarManager(BaseGrammarBackend& backend,
                          std::chrono::duration<double> poll_interval = std::chrono::milliseconds(5),
                          std::size_t max_poll_iterations = 10000);
  // True for a cache miss, including an already-completed future. A cache
  // hit returns a fresh matcher in grammar or marks the request aborted.
  bool process_req_with_grammar(const ReqPtr& req, std::string_view kind,
                                std::string_view payload,
                                std::unique_ptr<TokenConstraint>& grammar);
  [[nodiscard]] bool has_waiting_grammars() const {
    // Polling also drops references to rows transferred or retired by the
    // scheduler, including the last grammar before an idle interval.
    (void)requests_.items();
    return !grammar_queue_.empty();
  }
  [[nodiscard]] std::size_t size() const { return grammar_queue_.size(); }
  [[nodiscard]] std::vector<ReadyRequest> get_ready_grammar_requests();
  void abort_requests(std::string_view rid, bool abort_all);
  void clear();
  void set_sync(GrammarSync sync) { sync_ = std::move(sync); }

private:
  struct Entry {
    ReqPtr req;
    GrammarKey grammar_key;
    BaseGrammarBackend::Future grammar;
    std::size_t grammar_wait_ct = 0;
  };
  BaseGrammarBackend& grammar_backend_;
  ReqList requests_{ListKind::Grammar};
  std::vector<Entry> grammar_queue_;
  std::chrono::duration<double> poll_interval_;
  std::size_t max_poll_iterations_;
  GrammarSync sync_;
};

} // namespace qvac_grid
