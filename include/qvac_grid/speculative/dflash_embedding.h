#pragma once
#include <ATen/core/Tensor.h>
#include <cstdint>
#include <filesystem>
#include <optional>

namespace qvac_grid {
class NcclGroup;
class VocabParallelEmbedding;
// Startup-only: merges the draft's trained mask-token embedding, if present,
// into the target's embedding table. The target retains the table; this call
// owns only the loaded checkpoint.
bool merge_dflash_trained_mask_embedding(const std::optional<std::filesystem::path>&,
    std::int64_t mask_token_id, const VocabParallelEmbedding&);
// The full [num_embeddings, hidden] table of a vocabulary-parallel embedding,
// rebuilt on the table's own group before attention-DP shards can go idle. A
// one-rank table without added vocabulary is its own weight (a view).
// `group` is that group (null for one rank); its rank and size must match.
at::Tensor gather_vocab_parallel_table(const VocabParallelEmbedding&, NcclGroup* group);
// The assembly half on already gathered shards: [world, rows_per_partition,
// hidden] in rank order, each holding its original then added vocabulary.
at::Tensor assemble_vocab_parallel_table(const VocabParallelEmbedding&, const at::Tensor& shards);
}  // namespace qvac_grid
