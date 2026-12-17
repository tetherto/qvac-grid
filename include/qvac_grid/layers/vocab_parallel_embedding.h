#pragma once

#include "qvac_grid/layers/linear/linear.h"

#include <ATen/ATen.h>

#include <cstdint>
#include <optional>
#include <string>

namespace qvac_grid {

inline constexpr std::int64_t kDefaultVocabPaddingSize = 64;

[[nodiscard]] constexpr std::int64_t pad_vocab_size(std::int64_t vocab_size,
                                                    std::int64_t pad_to = kDefaultVocabPaddingSize) {
  return (vocab_size + pad_to - 1) / pad_to * pad_to;
}

// VocabParallelEmbeddingShardIndices: this rank's slice of the padded
// original vocabulary and of the padded added (LoRA) vocabulary.
struct VocabParallelEmbeddingShardIndices {
  std::int64_t padded_org_vocab_start_index = 0;
  std::int64_t padded_org_vocab_end_index = 0;
  std::int64_t padded_added_vocab_start_index = 0;
  std::int64_t padded_added_vocab_end_index = 0;
  std::int64_t org_vocab_start_index = 0;
  std::int64_t org_vocab_end_index = 0;
  std::int64_t added_vocab_start_index = 0;
  std::int64_t added_vocab_end_index = 0;

  [[nodiscard]] std::int64_t num_org_elements() const noexcept {
    return org_vocab_end_index - org_vocab_start_index;
  }
  [[nodiscard]] std::int64_t num_org_elements_padded() const noexcept {
    return padded_org_vocab_end_index - padded_org_vocab_start_index;
  }
  [[nodiscard]] std::int64_t num_added_elements_padded() const noexcept {
    return padded_added_vocab_end_index - padded_added_vocab_start_index;
  }
  [[nodiscard]] std::int64_t num_org_vocab_padding() const noexcept {
    return num_org_elements_padded() - num_org_elements();
  }
  [[nodiscard]] std::int64_t num_elements_padded() const noexcept {
    return num_org_elements_padded() + num_added_elements_padded();
  }
};

struct VocabParallelOptions {
  at::ScalarType params_dtype = at::kBFloat16;
  std::optional<std::int64_t> org_num_embeddings;
  std::int64_t padding_size = kDefaultVocabPaddingSize;
  const QuantizationConfig* quant_config = nullptr;
  std::string prefix;
  at::Device device = at::Device(at::kCPU);
  // The vocabulary-parallel group; enable_tp=False is a group of one.
  LinearParallelGroup tp_group;
  const PackageKernels* kernels = nullptr;
  const AutotuneTable* tuning = nullptr;
  bool enable_tp = true;
  bool use_attn_tp_group = false;
  std::optional<LinearParallelGroup> attn_tp_group;
  [[nodiscard]] LinearParallelGroup resolved_tp_group() const;
};

// VocabParallelEmbedding: the vocabulary split across ranks, padded so the
// partitions are equal; padded rows load as zeros. forward returns this
// rank's embeddings, zero for ids outside its shard; the caller sums the
// ranks (tensor_model_parallel_all_reduce runs in its collective, as for
// RowParallelLinear). A LinearBase here so the quantization configs give it
// a method through get_quant_method (C++ has no duck typing; LayerKind stands
// for the class).
class VocabParallelEmbedding : public LinearBase {
 public:
  VocabParallelEmbedding(std::int64_t num_embeddings, std::int64_t embedding_dim,
                         VocabParallelOptions options);

  // input_ids [T] -> [T, embedding_dim]: this rank's shard of the lookup.
  [[nodiscard]] at::Tensor forward(const at::Tensor& input_ids) const override;

  void weight_loader(Parameter& param, const at::Tensor& loaded_weight,
                     const LoadedShardId& loaded_shard_id) override;
  // create_weights(..., weight_loader=self.weight_loader) for every method.
  [[nodiscard]] WeightLoader method_weight_loader() override { return bound_weight_loader(); }

  [[nodiscard]] const VocabParallelEmbeddingShardIndices& shard_indices() const noexcept {
    return shard_indices_;
  }
  // The shard indices of another rank of this layer's vocabulary group (for
  // DFlash's full-table reconstruction).
  [[nodiscard]] VocabParallelEmbeddingShardIndices shard_indices_of(std::int64_t rank) const;
  [[nodiscard]] std::int64_t num_embeddings() const noexcept { return num_embeddings_; }
  [[nodiscard]] std::int64_t org_vocab_size() const noexcept { return org_vocab_size_; }
  [[nodiscard]] std::int64_t num_embeddings_padded() const noexcept {
    return num_embeddings_padded_;
  }
  [[nodiscard]] std::int64_t num_embeddings_per_partition() const noexcept {
    return num_embeddings_per_partition_;
  }
  [[nodiscard]] std::int64_t embedding_dim() const noexcept { return embedding_dim_; }

 protected:
  struct Sizes {
    std::int64_t padding_size, org_vocab_size, org_vocab_size_padded, num_embeddings_padded;
    VocabParallelEmbeddingShardIndices shard_indices;
  };
  VocabParallelEmbedding(std::int64_t num_embeddings, std::int64_t embedding_dim,
                         const VocabParallelOptions& options, LayerKind kind, Sizes sizes);
  [[nodiscard]] static Sizes sizes(std::int64_t num_embeddings,
                                   const VocabParallelOptions& options);

  std::int64_t num_embeddings_;
  std::int64_t org_vocab_size_;
  std::int64_t padding_size_;
  std::int64_t org_vocab_size_padded_;
  std::int64_t num_embeddings_padded_;
  std::int64_t num_embeddings_per_partition_;
  std::int64_t embedding_dim_;
  VocabParallelEmbeddingShardIndices shard_indices_;
};

// ParallelLMHead: the vocabulary-parallel output projection. Its weight is
// loaded like the embedding's; logits are its quant method's apply over the
// hidden states (LogitsProcessor), this rank's vocabulary slice.
class ParallelLMHead final : public VocabParallelEmbedding {
 public:
  ParallelLMHead(std::int64_t num_embeddings, std::int64_t embedding_dim,
                 VocabParallelOptions options, bool bias = false);
  // ParallelLMHead.forward raises: the sampler uses its weights.
  [[nodiscard]] at::Tensor forward(const at::Tensor& input) const override;
  // The rank's logits slice: quant_method.apply(lm_head, hidden_states, bias).
  [[nodiscard]] at::Tensor logits(const at::Tensor& hidden_states) const;
};

}  // namespace qvac_grid
