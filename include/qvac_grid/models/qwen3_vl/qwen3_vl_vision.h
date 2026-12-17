#pragma once

#include "qvac_grid/layers/attention/vision_attention.h"
#include "qvac_grid/layers/vocab_parallel_embedding.h"
#include "qvac_grid/layers/rotary_embedding.h"
#include "qvac_grid/kernels/aot_kernel_package.h"
#include <array>

namespace qvac_grid {
using VisionGrid = std::vector<std::array<std::int64_t, 3>>;

struct Qwen3VLVisionConfig {
  std::int64_t hidden_size, num_heads, intermediate_size, out_hidden_size, depth;
  std::int64_t patch_size, temporal_patch_size, in_channels, spatial_merge_size;
  std::int64_t num_position_embeddings;
  std::string hidden_act;
  std::vector<std::int64_t> deepstack_visual_indexes;
  bool disable_merger_proj = false;
  static std::optional<Qwen3VLVisionConfig> from_model_directory(const std::filesystem::path&);
  void validate(LinearParallelGroup) const;
};

// A plain LayerNorm (BF16 affine, unlike the runtime's FP32-affine FlashInfer
// LayerNorm). There is no model-specific fused normalization.
class Qwen3VLVisionNorm {
 public:
  Qwen3VLVisionNorm(ModelWeights&, const std::string&, std::int64_t, const at::Device&, double);
  at::Tensor forward(const at::Tensor&) const;
 private:
  at::Tensor weight_, bias_;
  double eps_;
};
class Qwen3VLVisionPatchEmbed {
 public:
  Qwen3VLVisionPatchEmbed(ModelWeights&, const Qwen3VLVisionConfig&, const at::Device&,
                        const PackageKernels* = nullptr);
  at::Tensor forward(const at::Tensor&) const;
 private:
  at::Tensor weight_, bias_;
  const PackageKernels* kernels_;
};
class Qwen3_VisionMLP {
 public:
  Qwen3_VisionMLP(ModelWeights&, std::int64_t, std::int64_t, const std::string&,
      LinearOptions, const std::string&);
  at::Tensor forward(const at::Tensor&, const VisionReduce&) const;
 private:
  ColumnParallelLinear linear_fc1_;
  RowParallelLinear linear_fc2_;
  std::string act_;
};
class Qwen3_VisionBlock {
 public:
  Qwen3_VisionBlock(ModelWeights&, const Qwen3VLVisionConfig&, LinearOptions,
      const std::string&, double);
  at::Tensor forward(at::Tensor, const VisionAttentionMetadata&, const at::Tensor&,
      const at::Tensor&, const VisionQkvBackend&, const VisionReduce&) const;
 private:
  Qwen3VLVisionNorm norm1_, norm2_;
  VisionAttention attn_;
  Qwen3_VisionMLP mlp_;
};
class Qwen3VLMoeVisionPatchMerger {
 public:
  Qwen3VLMoeVisionPatchMerger(ModelWeights&, const Qwen3VLVisionConfig&,
      LinearOptions, const std::string&, bool postshuffle, double);
  at::Tensor forward(const at::Tensor&, const VisionReduce&) const;
 private:
  std::int64_t hidden_size_;
  bool postshuffle_, disabled_;
  Qwen3VLVisionNorm norm_;
  std::unique_ptr<ColumnParallelLinear> linear_fc1_;
  std::unique_ptr<RowParallelLinear> linear_fc2_;
};

class Qwen3VLMoeVisionModel {
 public:
  Qwen3VLMoeVisionModel(Qwen3VLVisionConfig, const at::Device&, LinearParallelGroup,
      const PackageKernels* = nullptr, const AutotuneTable* = nullptr, double norm_eps = 1e-6);
  void load_weights(TorchCheckpoint&);
  // Select the shared vision attention backend before capture.
  void prepare_attention(const AotKernelPackage&, KernelSelection, std::string_view mm_attention_backend = {});
  struct PreparedInput {
    at::Tensor patches, positions, cos, sin;
    VisionAttentionMetadata attention;
  };
  PreparedInput prepare(const at::Tensor&, const VisionGrid&, const VisionReduce&) const;
  at::Tensor forward(const PreparedInput&, const VisionReduce&) const;
  // Component inspection uses the same production modules.
  at::Tensor patch_embed(const at::Tensor& x) const { return patch_embed_->forward(x); }
  at::Tensor block(std::size_t i, at::Tensor x, const PreparedInput&, const VisionReduce&) const;
  at::Tensor merge(const at::Tensor& x, const VisionReduce& r) const { return merger_->forward(x, r); }
  ModelWeights& weights() { return weights_; }
  const Qwen3VLVisionConfig& config() const { return config_; }
  RotaryEmbedding* rotary_embedding() const { return rope_.get(); }
  std::int64_t omitted_resident_bytes(std::int64_t context,
      std::int64_t steps, std::int64_t drafts) const {
    return rope_->omitted_resident_bytes(context, steps, drafts);
  }
 private:
  at::Tensor position_embedding(const VisionGrid&, const VisionReduce&) const;
  at::Tensor position_embedding_vectorized(const VisionGrid&, const VisionReduce&) const;
  std::pair<at::Tensor, at::Tensor> rotary_positions(const VisionGrid&) const;
  void require_reduce(const VisionReduce&) const;
  Qwen3VLVisionConfig config_;
  at::Device device_;
  LinearParallelGroup group_;
  ModelWeights weights_;
  std::unique_ptr<Qwen3VLVisionPatchEmbed> patch_embed_;
  std::unique_ptr<VocabParallelEmbedding> pos_embed_;
  std::vector<std::unique_ptr<Qwen3_VisionBlock>> blocks_;
  std::unique_ptr<Qwen3VLMoeVisionPatchMerger> merger_;
  std::vector<std::unique_ptr<Qwen3VLMoeVisionPatchMerger>> deepstack_merger_list_;
  std::shared_ptr<RotaryEmbedding> rope_;
  std::unique_ptr<PackageKernels> attention_kernels_;
  std::shared_ptr<const VisionQkvBackend> attention_;
};
}  // namespace qvac_grid
