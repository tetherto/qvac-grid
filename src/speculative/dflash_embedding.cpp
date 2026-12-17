#include "qvac_grid/speculative/dflash_embedding.h"
#include "qvac_grid/layers/vocab_parallel_embedding.h"
#include "qvac_grid/distributed/nccl_group.h"
#include <caffe2/serialize/inline_container.h>
#include <torch/csrc/jit/serialization/import_read.h>
#include <ATen/core/grad_mode.h>
#include <stdexcept>

namespace qvac_grid {
bool merge_dflash_trained_mask_embedding(
    const std::optional<std::filesystem::path>& draft_path,
    std::int64_t mask_token_id, const VocabParallelEmbedding& target) {
  if (!draft_path) return false;
  const auto path = *draft_path / "mask_embedding.pt";
  if (!std::filesystem::exists(path)) return false;
  const auto& weight = target.param("weight").data;
  // Native tensor/dictionary deserialization, with no Python object loader.
  caffe2::serialize::PyTorchStreamReader reader(path.string());
  const auto saved = torch::jit::readArchiveAndTensors("data", "", "",
      std::nullopt, std::nullopt, weight.device(), reader).toGenericDict();
  const auto embedding = saved.at("embedding").toTensor();
  const auto saved_id = saved.at("mask_token_id").toInt();
  if (saved_id != mask_token_id)
    throw std::invalid_argument("DFLASH mask_embedding.pt was trained with mask_token_id=" +
        std::to_string(saved_id) + ", but the current resolved mask_token_id=" +
        std::to_string(mask_token_id) + ". These must match.");
  if (saved.contains("per_position") && saved.at("per_position").toBool())
    throw std::runtime_error("DFLASH per-position mask embeddings are not supported in "
        "inference yet (mask_embedding.pt per_position=True).");
  const auto& shard = target.shard_indices();
  at::NoGradGuard guard;
  if (shard.org_vocab_start_index <= mask_token_id && mask_token_id < shard.org_vocab_end_index)
    weight[mask_token_id - shard.org_vocab_start_index].copy_(embedding.to(weight.scalar_type()));
  return true;
}

namespace {
const at::Tensor& unquantized_table(const VocabParallelEmbedding& embedding) {
  // Native embeddings are unquantized (VocabParallelEmbedding::forward ports
  // UnquantizedEmbeddingMethod only); the weight rows are the table.
  if (!dynamic_cast<const UnquantizedEmbeddingMethod*>(&embedding.quant_method()))
    throw std::invalid_argument("DFLASH dp-attention embedding table requires an unquantized "
        "embedding; " + std::string(embedding.quant_method().name()) + " has no native lookup");
  return embedding.param("weight").data;
}
}  // namespace

at::Tensor assemble_vocab_parallel_table(const VocabParallelEmbedding& embedding,
    const at::Tensor& shards) {
  const auto world = embedding.tp_group().world_size;
  const auto rows = embedding.num_embeddings_per_partition();
  if (!shards.defined() || shards.dim() != 3 || shards.size(0) != world || shards.size(1) != rows)
    throw std::invalid_argument("DFLASH embedding shards must be [world, rows per partition, hidden]");
  at::NoGradGuard guard;
  auto full = at::empty({embedding.num_embeddings(), shards.size(2)}, shards.options());
  for (std::int64_t rank = 0; rank < world; ++rank) {
    const auto indices = embedding.shard_indices_of(rank);
    const auto shard = shards[rank];
    const auto original = indices.num_org_elements();
    const auto added = indices.added_vocab_end_index - indices.added_vocab_start_index;
    if (original > 0)
      full.narrow(0, indices.org_vocab_start_index, original).copy_(shard.narrow(0, 0, original));
    if (added > 0)
      full.narrow(0, indices.added_vocab_start_index, added)
          .copy_(shard.narrow(0, indices.num_org_elements_padded(), added));
  }
  return full;
}

at::Tensor gather_vocab_parallel_table(const VocabParallelEmbedding& embedding, NcclGroup* group) {
  const auto& weight = unquantized_table(embedding);
  const auto& partition = embedding.tp_group();
  if (partition.world_size == 1 && embedding.num_embeddings() == embedding.org_vocab_size())
    return weight.narrow(0, 0, embedding.num_embeddings());
  if (partition.world_size == 1) return assemble_vocab_parallel_table(embedding, weight.unsqueeze(0));
  if (!group || group->world_size() != partition.world_size || group->rank() != partition.rank_in_group)
    throw std::invalid_argument("DFLASH embedding table gather requires the embedding's own vocabulary group");
  auto gathered = at::empty({partition.world_size * weight.size(0), weight.size(1)}, weight.options());
  group->all_gather_into_tensor(gathered, weight.contiguous());
  return assemble_vocab_parallel_table(embedding,
      gathered.view({partition.world_size, weight.size(0), weight.size(1)}));
}
}  // namespace qvac_grid
