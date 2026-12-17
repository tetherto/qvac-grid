#pragma once

#include "qvac_grid/models/deepseek_v41/deepseek_v41_weight_mapping.h"
#include "qvac_grid/model_loader/model_weights.h"
#include "qvac_grid/layers/engram.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"

namespace qvac_grid {

class DeepseekAotOps;

// Model-owned dispatch to the shared parameter loaders. The checkpoint views
// are read-only and stay alive until all paired projections have been loaded.
using DeepseekV41ExpertLoader = std::function<void(
    Parameter&, const at::Tensor&, const std::string&, std::int64_t)>;
std::set<std::string> deepseek_v41_load_weights(
    TorchCheckpoint& checkpoint, ModelWeights& parameters,
    std::int64_t num_layers, std::int64_t num_experts, bool fuse_wqa_wkv,
    const std::map<std::string, DeepseekV41ExpertLoader>& expert_loaders = {},
    const std::function<std::string(std::string_view)>& checkpoint_name_map = {});

// FP8 block dequantization, used for SM90's BF16 wo_a parameter. Block
// dimensions are derived from the checkpoint, never assumed to be V4's 128x128.
at::Tensor deepseek_v41_dequant_fp8(const at::Tensor& weight,
                                  const at::Tensor& scale);

// SM90 Mxfp4MarlinMoEMethod's logical (pre-repack) parameters. Without expert
// parallelism every TP rank holds all experts with partitioned intermediate
// dimensions. With --ep-size EP dividing TP each group of TP / EP consecutive
// ranks holds a contiguous block of n_routed_experts / EP experts, the
// intermediate dimension partitioned over the group (the full size when EP ==
// TP), and skips the other experts' checkpoint tensors. The runner pads to its
// tile sizes only after loading.
class DeepseekV41ExpertWeights {
 public:
  DeepseekV41ExpertWeights(std::int64_t experts, std::int64_t hidden,
                          std::int64_t intermediate, std::int64_t rank,
                          std::int64_t tp, at::Device device, std::int64_t ep = 1,
                          bool nvfp4 = false);
  void bind(ModelWeights& parameters, const std::string& prefix,
            std::map<std::string, DeepseekV41ExpertLoader>& loaders);
  at::Tensor w13, w2, s13, s2, g13, g2, input13, input2;
 private:
  // Routed-expert partition: first local expert, and the intermediate
  // partition (moe_tp_size = TP / EP) with this rank's index in it.
  std::int64_t experts_, first_expert_, moe_tp_rank_, moe_tp_;
};

WeightLoader deepseek_v41_engram_row_loader(std::int64_t total_rows,
                                           std::int64_t row_start,
                                           std::int64_t rows);
// Model-owned checkpoint binding; shared EngramEmbedding owns storage/lookup.
class DeepseekV41EngramTable {
 public:
  DeepseekV41EngramTable(const DeepseekV41EngramLayout& layout,
                        std::size_t layer, std::int64_t total_rows,
                        std::int64_t dim, std::int64_t rank, std::int64_t tp,
                        at::Device device, EngramConfig config, NcclGroup* group, bool mxfp4 = false);
  void bind(ModelWeights& parameters, const std::string& prefix);
  std::unique_ptr<EngramEmbedding> embedding;
  at::Tensor weight, scale;
  std::int64_t row_start, rows;
 private:
  std::int64_t total_rows_;
};

}  // namespace qvac_grid
