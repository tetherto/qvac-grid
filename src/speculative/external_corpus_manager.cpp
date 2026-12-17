#include "qvac_grid/speculative/external_corpus_manager.h"

#include <stdexcept>
#include <utility>

namespace qvac_grid {
ExternalCorpusManager::ExternalCorpusManager(Worker worker, SendResponse response)
    : worker_(std::move(worker)), send_response_(std::move(response)) {
  if (!worker_.add_external_corpus || !worker_.commit_corpus_load ||
      !worker_.remove_external_corpus || !worker_.list_external_corpora || !send_response_)
    throw std::invalid_argument("ExternalCorpusManager requires worker operations and send_response");
}
ExternalCorpusManager::~ExternalCorpusManager() {
  // C++ worker/corpus storage cannot be destroyed while borrowed by a loader.
  // Shutdown does not publish or commit a deferred result.
  if (pending_) pending_->thread.join();
}
std::optional<AddExternalCorpusReqOutput> ExternalCorpusManager::add(AddExternalCorpusReqInput request) {
  if (pending_)
    return AddExternalCorpusReqOutput{false, "", "Another corpus load is already in progress.",
                                     0, request.request_id};
  complete_.store(false, std::memory_order_relaxed);
  pending_.emplace();
  pending_->request = std::move(request);
  try {
    pending_->thread = std::thread([this] {
      const auto& req = pending_->request;
      AddExternalCorpusReqOutput result;
      result.request_id = req.request_id;
      try {
        const auto loaded = worker_.add_external_corpus(req.corpus_id, req.token_chunks.value());
        result.success = true;
        result.corpus_id = req.corpus_id;
        result.loaded_token_count = loaded;
        result.message = "Loaded corpus '" + req.corpus_id + "' with " + std::to_string(loaded) + " tokens.";
      } catch (const std::exception& error) {
        result.message = error.what();
      }
      load_result_ = std::move(result);
      complete_.store(true, std::memory_order_release);
    });
  } catch (...) {
    pending_.reset();
    throw;
  }
  return std::nullopt;
}
void ExternalCorpusManager::check_pending_load() {
  if (!pending_ || !complete_.load(std::memory_order_acquire)) return;
  pending_->thread.join();
  auto request = std::move(pending_->request);
  pending_.reset();
  auto result = std::move(load_result_.value());
  load_result_.reset();
  if (result.success) worker_.commit_corpus_load(result.corpus_id, result.loaded_token_count);
  send_response_(std::move(result), request);
}
RemoveExternalCorpusReqOutput ExternalCorpusManager::remove(const RemoveExternalCorpusReqInput& req) {
  try {
    worker_.remove_external_corpus(req.corpus_id);
    return {true, "Removed corpus '" + req.corpus_id + "'.", req.request_id};
  } catch (const std::exception& error) {
    return {false, error.what(), req.request_id};
  }
}
ListExternalCorporaReqOutput ExternalCorpusManager::list(const ListExternalCorporaReqInput& req) {
  try {
    return {true, worker_.list_external_corpora(), "", req.request_id};
  } catch (const std::exception& error) {
    return {false, {}, error.what(), req.request_id};
  }
}
}  // namespace qvac_grid
