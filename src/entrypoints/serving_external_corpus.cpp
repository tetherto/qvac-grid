#include "qvac_grid/entrypoints/serving_external_corpus.h"

namespace qvac_grid {
ExternalCorpusHttpResult serve_external_corpus(std::string_view path, const json::Value& body,
    GenerationRuntime& runtime) {
  using json::Value;
  const auto response = [](bool success, Value::Object fields) {
    fields.emplace("success", Value(success));
    return ExternalCorpusHttpResult{success ? 200 : 400, Value(std::move(fields))};
  };
  if (path == "/list_external_corpora") {
    const auto result = runtime.list_external_corpora();
    Value::Object counts;
    for (const auto& [id, count] : result.corpus_token_counts) counts.emplace(id, Value(count));
    return response(result.success, {{"message", Value(result.message)}, {"corpus_token_counts", Value(std::move(counts))}});
  }
  if (path == "/remove_external_corpus") {
    const auto& object = body.object();
    const auto it = object.find("corpus_id");
    if (it == object.end() || it->second.is_null() || (it->second.is_string() && it->second.string().empty()))
      return response(false, {{"message", Value(std::string("corpus_id is required."))}});
    const auto result = runtime.remove_external_corpus(it->second.string());
    return response(result.success, {{"message", Value(result.message)}});
  }
  if (path == "/add_external_corpus") {
    AddExternalCorpusReqInput req;
    try {
      for (const auto& [key, value] : body.object()) {
        if (key == "corpus_id") { if (!value.is_null()) req.corpus_id = value.string(); }
        else if (key == "file_path") { if (!value.is_null()) req.file_path = value.string(); }
        else if (key == "documents") {
          if (!value.is_null()) {
            req.documents.emplace();
            for (const auto& doc : value.array()) req.documents->push_back(doc.string());
          }
        } else if (key != "token_chunks") throw std::invalid_argument("Unexpected keyword argument '" + key + "'");
      }
    } catch (const std::exception& error) { return response(false, {{"message", Value(std::string(error.what()))}}); }
    const auto result = runtime.add_external_corpus(std::move(req));
    return response(result.success, {{"corpus_id", Value(result.corpus_id)}, {"message", Value(result.message)},
        {"loaded_token_count", Value(static_cast<std::int64_t>(result.loaded_token_count))}});
  }
  throw std::invalid_argument("unknown external corpus route");
}
}  // namespace qvac_grid
