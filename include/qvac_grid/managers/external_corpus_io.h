#pragma once

// External-corpus control messages. The tokenizer resolves file_path/documents
// into token_chunks before scheduler transport.
#include "qvac_grid/speculative/ngram_corpus.h"
#include <variant>
#include <type_traits>

namespace qvac_grid {
struct AddExternalCorpusReqInput {
  std::string request_id;
  std::string corpus_id;
  std::optional<std::string> file_path;
  std::optional<std::vector<std::string>> documents;
  std::optional<std::vector<NgramTokens>> token_chunks;
  bool operator==(const AddExternalCorpusReqInput&) const = default;
};
struct AddExternalCorpusReqOutput {
  bool success = false;
  std::string corpus_id;
  std::string message;
  std::size_t loaded_token_count = 0;
  std::string request_id;
  bool operator==(const AddExternalCorpusReqOutput&) const = default;
};
struct RemoveExternalCorpusReqInput {
  std::string corpus_id;
  std::string request_id;
  bool operator==(const RemoveExternalCorpusReqInput&) const = default;
};
struct RemoveExternalCorpusReqOutput {
  bool success = false;
  std::string message;
  std::string request_id;
  bool operator==(const RemoveExternalCorpusReqOutput&) const = default;
};
struct ListExternalCorporaReqInput {
  std::string request_id;
  bool operator==(const ListExternalCorporaReqInput&) const = default;
};
struct ListExternalCorporaReqOutput {
  bool success = false;
  std::map<std::string, std::int64_t> corpus_token_counts;
  std::string message;
  std::string request_id;
  bool operator==(const ListExternalCorporaReqOutput&) const = default;
};
// C++ envelopes for the existing typed scheduler control transport.
struct ExternalCorpusReqInput {
  std::variant<AddExternalCorpusReqInput, RemoveExternalCorpusReqInput, ListExternalCorporaReqInput> request;
  bool operator==(const ExternalCorpusReqInput&) const = default;
};
struct ExternalCorpusReqOutput {
  std::variant<AddExternalCorpusReqOutput, RemoveExternalCorpusReqOutput, ListExternalCorporaReqOutput> result;
  bool operator==(const ExternalCorpusReqOutput&) const = default;
};
inline std::string external_corpus_request_id(const ExternalCorpusReqInput& req) {
  return std::visit([](const auto& value) { return value.request_id; }, req.request);
}
inline std::string external_corpus_request_id(const ExternalCorpusReqOutput& req) {
  return std::visit([](const auto& value) { return value.request_id; }, req.result);
}
inline ExternalCorpusReqOutput external_corpus_error(const ExternalCorpusReqInput& req, const std::string& message) {
  return std::visit([&](const auto& value) -> ExternalCorpusReqOutput {
    using T = std::decay_t<decltype(value)>;
    if constexpr (std::is_same_v<T, AddExternalCorpusReqInput>)
      return {AddExternalCorpusReqOutput{false, "", message, 0, value.request_id}};
    else if constexpr (std::is_same_v<T, RemoveExternalCorpusReqInput>)
      return {RemoveExternalCorpusReqOutput{false, message, value.request_id}};
    else
      return {ListExternalCorporaReqOutput{false, {}, message, value.request_id}};
  }, req.request);
}
}  // namespace qvac_grid
