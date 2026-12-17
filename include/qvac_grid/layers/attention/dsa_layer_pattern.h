#pragma once

#include "qvac_grid/utils/json.h"
#include <cstdint>
#include <vector>

namespace qvac_grid {
// Whether a DSA layer reuses an earlier layer's top-k. Precedence:
// indexer_types ("shared" reuses the previous layer's top-k), cli_factor,
// index_topk_pattern ("S"), then index_topk_freq / index_skip_topk_offset.
// `config` is the resolved text config. A skipping layer builds no indexer
// and its pool slot owns no index cache (DSATokenToKVPool skip_topk_layers).
bool dsa_layer_skips_topk(const json::Value::Object& config, std::int64_t layer_id);
// The pool's skip_topk_layers for the given global layer ids. Draft (NextN)
// pools keep their own index storage, as _build_*_kv_pool passes None there.
std::vector<bool> dsa_skip_topk_layers(const json::Value::Object& config,
    const std::vector<std::int64_t>& layer_ids, bool is_draft);
}  // namespace qvac_grid
