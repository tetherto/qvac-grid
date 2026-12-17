#pragma once

#include "qvac_grid/managers/external_corpus_io.h"

#include <atomic>
#include <thread>

namespace qvac_grid {
// Scheduler-only methods, except for the one loader thread. The borrowed worker
// must outlive the manager. Worker calls go through typed function members.
class ExternalCorpusManager {
 public:
  struct Worker {
    std::function<std::size_t(const std::string&, const std::vector<NgramTokens>&)> add_external_corpus;
    std::function<void(const std::string&, std::size_t)> commit_corpus_load;
    std::function<void(const std::string&)> remove_external_corpus;
    std::function<std::map<std::string, std::int64_t>()> list_external_corpora;
  };
  using SendResponse = std::function<void(AddExternalCorpusReqOutput, const AddExternalCorpusReqInput&)>;
  ExternalCorpusManager(Worker, SendResponse);
  ~ExternalCorpusManager();
  ExternalCorpusManager(const ExternalCorpusManager&) = delete;
  ExternalCorpusManager& operator=(const ExternalCorpusManager&) = delete;

  [[nodiscard]] std::optional<AddExternalCorpusReqOutput> add(AddExternalCorpusReqInput);
  [[nodiscard]] RemoveExternalCorpusReqOutput remove(const RemoveExternalCorpusReqInput&);
  [[nodiscard]] ListExternalCorporaReqOutput list(const ListExternalCorporaReqInput&);
  void check_pending_load();
  [[nodiscard]] bool has_pending_load() const noexcept { return pending_.has_value(); }

 private:
  Worker worker_;
  SendResponse send_response_;
  struct PendingLoad {
    AddExternalCorpusReqInput request;
    std::thread thread;
  };
  std::optional<PendingLoad> pending_;
  std::optional<AddExternalCorpusReqOutput> load_result_;
  // C++ needs an explicit cross-thread completion publication before join.
  std::atomic<bool> complete_{false};
};
}  // namespace qvac_grid
