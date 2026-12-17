#pragma once
#include "qvac_grid/model_executor/generation_runtime.h"
#include "qvac_grid/utils/json.h"

namespace qvac_grid {
struct ExternalCorpusHttpResult { int status; json::Value body; };
// The external-corpus routes. Tokenization belongs to the runtime's tokenizer
// manager; the HTTP handler only converts messages.
[[nodiscard]] ExternalCorpusHttpResult serve_external_corpus(
    std::string_view path, const json::Value& request, GenerationRuntime&);
}  // namespace qvac_grid
