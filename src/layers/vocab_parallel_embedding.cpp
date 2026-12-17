#include "qvac_grid/layers/vocab_parallel_embedding.h"

#include <algorithm>
#include <bit>
#include <c10/cuda/CUDAStream.h>
#include "qvac_grid/kernels/triton_specialization.h"
#include "qvac_grid/kernels/package_kernels.h"
#include <stdexcept>
#include <utility>

namespace qvac_grid {
namespace {

std::int64_t divide(std::int64_t numerator, std::int64_t denominator) {
  if (denominator <= 0 || numerator % denominator != 0)
    throw std::invalid_argument(std::to_string(numerator) + " is not divisible by " +
                                std::to_string(denominator));
  return numerator / denominator;
}

// vocab_range_from_global_vocab_size.
std::pair<std::int64_t, std::int64_t> vocab_range(std::int64_t global_vocab_size,
                                                  std::int64_t rank, std::int64_t world_size,
                                                  std::int64_t offset = 0) {
  const auto per_partition = divide(global_vocab_size, world_size);
  return {rank * per_partition + offset, (rank + 1) * per_partition + offset};
}

}  // namespace

LinearParallelGroup VocabParallelOptions::resolved_tp_group() const {
  if (!enable_tp) {
    if (use_attn_tp_group)
      throw std::invalid_argument("VocabParallelEmbedding: attention TP requires enable_tp");
    return {};
  }
  if (use_attn_tp_group && !attn_tp_group)
    throw std::invalid_argument("VocabParallelEmbedding: missing attention TP group");
  const auto group = use_attn_tp_group ? *attn_tp_group : tp_group;
  if (group.world_size <= 0 || group.rank_in_group < 0 || group.rank_in_group >= group.world_size)
    throw std::invalid_argument("VocabParallelEmbedding: invalid vocabulary group");
  return group;
}

VocabParallelEmbedding::Sizes VocabParallelEmbedding::sizes(std::int64_t num_embeddings,
                                                            const VocabParallelOptions& options) {
  const auto group = options.resolved_tp_group();
  const auto tp_rank = group.rank_in_group;
  const auto tp_size = group.world_size;
  Sizes sizes{};
  sizes.org_vocab_size = options.org_num_embeddings.value_or(num_embeddings);
  sizes.padding_size = options.padding_size;
  if (pad_vocab_size(sizes.org_vocab_size, sizes.padding_size) % tp_size != 0)
    sizes.padding_size *= tp_size;
  sizes.org_vocab_size_padded = pad_vocab_size(sizes.org_vocab_size, sizes.padding_size);
  sizes.num_embeddings_padded =
      pad_vocab_size(sizes.org_vocab_size_padded + num_embeddings - sizes.org_vocab_size,
                     sizes.padding_size);
  auto& indices = sizes.shard_indices;
  std::tie(indices.padded_org_vocab_start_index, indices.padded_org_vocab_end_index) =
      vocab_range(sizes.org_vocab_size_padded, tp_rank, tp_size);
  std::tie(indices.padded_added_vocab_start_index, indices.padded_added_vocab_end_index) =
      vocab_range(sizes.num_embeddings_padded - sizes.org_vocab_size_padded, tp_rank, tp_size,
                  sizes.org_vocab_size);
  indices.org_vocab_start_index =
      std::min(indices.padded_org_vocab_start_index, sizes.org_vocab_size);
  indices.org_vocab_end_index = std::min(indices.padded_org_vocab_end_index, sizes.org_vocab_size);
  indices.added_vocab_start_index =
      std::min(indices.padded_added_vocab_start_index, num_embeddings);
  indices.added_vocab_end_index = std::min(indices.padded_added_vocab_end_index, num_embeddings);
  return sizes;
}

VocabParallelEmbeddingShardIndices VocabParallelEmbedding::shard_indices_of(
    std::int64_t rank) const {
  const auto world = tp_group_.world_size;
  if (rank < 0 || rank >= world)
    throw std::invalid_argument(prefix_ + ": vocabulary rank outside its group");
  // The shard indices of `rank`, computed as sizes() computes this rank's.
  VocabParallelEmbeddingShardIndices indices;
  std::tie(indices.padded_org_vocab_start_index, indices.padded_org_vocab_end_index) =
      vocab_range(org_vocab_size_padded_, rank, world);
  std::tie(indices.padded_added_vocab_start_index, indices.padded_added_vocab_end_index) =
      vocab_range(num_embeddings_padded_ - org_vocab_size_padded_, rank, world, org_vocab_size_);
  indices.org_vocab_start_index = std::min(indices.padded_org_vocab_start_index, org_vocab_size_);
  indices.org_vocab_end_index = std::min(indices.padded_org_vocab_end_index, org_vocab_size_);
  indices.added_vocab_start_index = std::min(indices.padded_added_vocab_start_index, num_embeddings_);
  indices.added_vocab_end_index = std::min(indices.padded_added_vocab_end_index, num_embeddings_);
  return indices;
}

VocabParallelEmbedding::VocabParallelEmbedding(std::int64_t num_embeddings,
                                               std::int64_t embedding_dim,
                                               VocabParallelOptions options)
    : VocabParallelEmbedding(num_embeddings, embedding_dim, options,
                             LayerKind::VocabParallelEmbedding, sizes(num_embeddings, options)) {}

VocabParallelEmbedding::VocabParallelEmbedding(std::int64_t num_embeddings,
                                               std::int64_t embedding_dim,
                                               const VocabParallelOptions& options,
                                               LayerKind kind, Sizes sizes)
    : LinearBase(embedding_dim, sizes.num_embeddings_padded, false, options.params_dtype,
                 options.quant_config, options.prefix, options.device, options.resolved_tp_group(),
                 options.kernels, options.tuning, kind),
      num_embeddings_(num_embeddings),
      org_vocab_size_(sizes.org_vocab_size),
      padding_size_(sizes.padding_size),
      org_vocab_size_padded_(sizes.org_vocab_size_padded),
      num_embeddings_padded_(sizes.num_embeddings_padded),
      num_embeddings_per_partition_(divide(sizes.num_embeddings_padded, tp_group_.world_size)),
      embedding_dim_(embedding_dim),
      shard_indices_(sizes.shard_indices) {
  if (shard_indices_.num_elements_padded() != num_embeddings_per_partition_)
    throw std::logic_error(prefix_ + ": vocabulary shard does not match its partition");
  quant_method_->create_weights(*this, embedding_dim_, {num_embeddings_per_partition_},
                                embedding_dim_, num_embeddings_padded_, params_dtype_);
}

void VocabParallelEmbedding::weight_loader(Parameter& param, const at::Tensor& loaded_weight,
                                           const LoadedShardId& loaded_shard_id) {
  if (!std::holds_alternative<std::monostate>(loaded_shard_id))
    throw std::invalid_argument(prefix_ + ": VocabParallelEmbedding.weight_loader takes no shard id");
  if (!param.output_dim) {
    auto loaded = loaded_weight;
    if (loaded.dim() == 0 && param.data.dim() == 1 && param.data.numel() == 1)
      loaded = loaded.reshape({1});
    if (param.data.sizes() != loaded.sizes())
      throw std::runtime_error(prefix_ + ": VocabParallelEmbedding parameter shape mismatch");
    param.data.copy_(loaded);
    return;
  }
  const auto dim = *param.output_dim;
  const auto start_idx = shard_indices_.org_vocab_start_index;
  const auto shard_size = shard_indices_.org_vocab_end_index - start_idx;
  if (loaded_weight.size(dim) != org_vocab_size_)
    throw std::runtime_error(prefix_ + ": checkpoint vocabulary " +
                             std::to_string(loaded_weight.size(dim)) + " != org_vocab_size " +
                             std::to_string(org_vocab_size_));
  const auto loaded = loaded_weight.narrow(dim, start_idx, shard_size);
  param.data.narrow(0, 0, loaded.size(0)).copy_(loaded);
  param.data.narrow(0, loaded.size(0), param.data.size(0) - loaded.size(0)).fill_(0);
}

at::Tensor VocabParallelEmbedding::forward(const at::Tensor& input_ids) const {
  const auto* method = dynamic_cast<const UnquantizedEmbeddingMethod*>(quant_method_.get());
  if (!method)
    throw std::invalid_argument(prefix_ + ": " + std::string(quant_method_->name()) +
                                " has no embedding (only UnquantizedEmbeddingMethod is ported)");
  if (tp_group_.world_size == 1) return method->embedding(*this, input_ids);
  // get_masked_input_and_mask: ids outside this shard look up row 0 and are
  // zeroed after the gather.
  const auto& s = shard_indices_;
  const auto& weight = param("weight").data;
  if (input_ids.is_cuda() && input_ids.is_contiguous() &&
      (input_ids.scalar_type() == at::kInt || input_ids.scalar_type() == at::kLong) &&
      weight.is_cuda() && weight.dim() == 2 && weight.stride(1) == 1 &&
      (weight.scalar_type() == at::kHalf || weight.scalar_type() == at::kBFloat16 ||
       weight.scalar_type() == at::kFloat)) {
    if (!kernels_) throw std::invalid_argument(prefix_ + ": fused embedding requires a kernel package");
    const auto block = std::min<std::int64_t>(1024, std::bit_ceil(static_cast<std::uint64_t>(embedding_dim_)));
    auto output = at::empty({input_ids.numel(), embedding_dim_}, weight.options());
    TritonLaunchArgs args;
    args.pointer(input_ids).pointer(weight).pointer(output)
        .constexpr_int(embedding_dim_).constexpr_int(weight.stride(0))
        .constexpr_int(s.org_vocab_start_index).constexpr_int(s.org_vocab_end_index)
        .constexpr_int(s.num_org_vocab_padding()).constexpr_int(s.added_vocab_start_index)
        .constexpr_int(s.added_vocab_end_index).constexpr_int(block);
    if (input_ids.numel()) kernels_->launch_triton("_vocab_parallel_embedding_kernel", args,
        "{'num_warps': 8, 'debug': False, 'instrumentation_mode': ''}",
        {static_cast<std::uint32_t>(input_ids.numel()),
         static_cast<std::uint32_t>((embedding_dim_ + block - 1) / block), 1},
        reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream(input_ids.get_device()).stream()));
    auto shape = input_ids.sizes().vec();
    shape.push_back(embedding_dim_);
    return output.view(shape);
  }

  const auto org_mask = (input_ids >= s.org_vocab_start_index) & (input_ids < s.org_vocab_end_index);
  const auto added_mask =
      (input_ids >= s.added_vocab_start_index) & (input_ids < s.added_vocab_end_index);
  const auto added_offset =
      s.added_vocab_start_index - (s.org_vocab_end_index - s.org_vocab_start_index) -
      s.num_org_vocab_padding();
  const auto valid_offset =
      org_mask * s.org_vocab_start_index + added_mask * added_offset;
  const auto vocab_mask = org_mask | added_mask;
  const auto masked_input = vocab_mask * (input_ids - valid_offset);
  auto output = method->embedding(*this, masked_input);
  output.masked_fill_(vocab_mask.logical_not().unsqueeze(-1), 0);
  return output;
}

ParallelLMHead::ParallelLMHead(std::int64_t num_embeddings, std::int64_t embedding_dim,
                               VocabParallelOptions options, bool bias)
    : VocabParallelEmbedding(num_embeddings, embedding_dim, options, LayerKind::ParallelLMHead,
                             sizes(num_embeddings, options)) {
  if (bias) {
    auto parameter = std::make_unique<Parameter>(
        at::empty({num_embeddings_per_partition_}, param_options(params_dtype_)));
    parameter->output_dim = 0;
    parameter->weight_loader = bound_weight_loader();
    register_parameter("bias", std::move(parameter));
  } else {
    register_parameter("bias", nullptr);
  }
}

at::Tensor ParallelLMHead::forward(const at::Tensor&) const {
  throw std::logic_error("LMHead's weights should be used in the sampler.");
}

at::Tensor ParallelLMHead::logits(const at::Tensor& hidden_states) const {
  return quant_method_->apply(*this, hidden_states, bias());
}

}  // namespace qvac_grid
