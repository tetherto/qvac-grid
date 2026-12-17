#pragma once

#include "qvac_grid/layers/moe/expert_partition.h"
#include "qvac_grid/layers/quantization/fp8.h"
#include "qvac_grid/model_loader/model_weights.h"
#include "qvac_grid/models/glm_moe_dsa/glm_moe_dsa_config.h"
#include "qvac_grid/models/glm_moe_dsa/glm_moe_dsa_weight_mapping.h"

#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace qvac_grid {
class AutotuneTable;

class PackageKernels;
class TorchCheckpoint;

// Dequantizes block FP8: [.., n, k] with fp32 block scales
// [.., ceil(n/bn), ceil(k/bk)] -> dtype, computed in fp32 with ATen; works on
// meta tensors.
[[nodiscard]] at::Tensor glm_moe_dsa_block_quant_dequant(const at::Tensor& weight,
    const at::Tensor& scale, std::array<std::int64_t, 2> block, at::ScalarType dtype);

// The checkpoint-shaped parameter graph of one rank: GlmMoeDsaForCausalLM
// (DeepseekV2ForCausalLM) or, with nextn, GlmMoeDsaForCausalLMNextN
// (DeepseekModelNextN). Every projection is a shared LinearBase with the
// checkpoint's Fp8Config, so TP sharding, block-scale sharding and dense FP8
// processing (seam (a), Fp8LinearMethod) are the shared loaders'. Routed
// experts are FusedMoE-layout logical tensors consumed by seam (c).
//
// Construction on the meta device allocates nothing; the CPU audit
// (tests/glm_moe_dsa) loads meta tensors of every checkpoint header through
// the same routes and loaders to prove every tensor is consumed and every
// parameter is complete.
class GlmMoeDsaParameters {
 public:
  struct Options {
    LinearParallelGroup tp;
    // Attention data parallelism: q_b/kv_b/o_proj (and the MLA absorption
    // heads) shard over the attention-TP group, the embedding's vocabulary
    // too (VocabParallelEmbedding use_attn_tp_group); dense/MoE stay on tp.
    // Equal to tp without attention DP.
    std::optional<LinearParallelGroup> attn_tp;
    bool dp_attention = false;
    // --enable-dp-lm-head: lm_head vocabulary over attention TP.
    bool enable_dp_lm_head = false;
    at::Device device = at::Device(at::kMeta);
    // Null only for the CPU audit: weights are then loaded and checked but
    // not processed by their quant methods (process_weights_after_loading).
    const PackageKernels* kernels = nullptr;
    // The package's autotune table (ModelOpt FP8 linears of an NVFP4
    // checkpoint); held for the linears' lifetime.
    std::shared_ptr<const AutotuneTable> tuning;
    bool nextn = false;
    std::int64_t num_fused_shared_experts = 0;
    // MoE expert parallelism over the TP group (--ep-size): this rank keeps
    // its contiguous block of routed experts, each sharded over TP / EP.
    std::int64_t ep_size = 1;
    // The resolved MoE runner. FusedMoE._weight_loader_impl stores w13 as
    // [up; gate] for flashinfer_trtllm ("Flashinfer assumes w31 format"),
    // weights and block scales alike; otherwise [gate; up].
    std::string moe_runner_backend;
  };
  GlmMoeDsaParameters(const GlmMoeDsaConfig&, Options);
  GlmMoeDsaParameters(const GlmMoeDsaParameters&) = delete;
  GlmMoeDsaParameters& operator=(const GlmMoeDsaParameters&) = delete;

  // One checkpoint tensor: name and a lazy getter (mmap view or meta).
  using Visit = std::function<void(const std::string&, const std::function<at::Tensor()>&)>;
  struct LoadReport {
    std::size_t routed = 0;  // tensors consumed by this model
    std::map<std::string, std::size_t> skipped;  // reason -> count
  };
  // do_load_weights + post_load_weights + process_weights_after_loading.
  // Throws on a tensor with no destination, an incomplete stack or pair,
  // or a parameter the checkpoint does not provide.
  LoadReport load(const std::function<void(const Visit&)>& sources);
  LoadReport load(TorchCheckpoint& checkpoint);

  [[nodiscard]] const GlmMoeDsaConfig& config() const noexcept { return config_; }
  [[nodiscard]] const Options& options() const noexcept { return options_; }
  // Attention DP with attention TP 1: the unfused shared expert holds its full
  // weights on every rank and runs on the rank's own rows; the MoE gather and
  // return then carry the routed experts only.
  [[nodiscard]] bool local_shared_experts() const noexcept {
    return options_.dp_attention && options_.attn_tp && options_.attn_tp->world_size == 1 &&
           config_.n_shared_experts > 0 && options_.num_fused_shared_experts == 0;
  }
  [[nodiscard]] const ModelWeights& bindings() const noexcept { return weights_; }
  [[nodiscard]] ModelWeights& bindings() noexcept { return weights_; }
  [[nodiscard]] LinearBase& linear(const std::string& name) const;
  [[nodiscard]] bool has_linear(const std::string& name) const { return linears_.contains(name); }
  [[nodiscard]] const at::Tensor& tensor(const std::string& name) const;
  [[nodiscard]] bool has(const std::string& name) const { return weights_.parameters.contains(name); }
  // Module prefix of a decoder layer: model.layers.<l> or model.decoder.
  [[nodiscard]] std::string layer_prefix(std::int64_t layer) const;
  // Layer ids of this graph (target: 0..L-1; NEXTN: {L}).
  [[nodiscard]] std::vector<std::int64_t> layer_ids() const;
  [[nodiscard]] bool owns_indexer(std::int64_t layer) const;
  // MLA absorption tensors (post_load_weights): BF16 W_KC [H, nope, kv_lora]
  // (column-major per head) and W_VC [H, kv_lora, v].
  [[nodiscard]] const at::Tensor& w_kc(std::int64_t layer) const { return w_kc_.at(layer); }
  [[nodiscard]] const at::Tensor& w_vc(std::int64_t layer) const { return w_vc_.at(layer); }
  // Fp8Config for block-FP8 checkpoints, ModelOptMixedPrecisionConfig for
  // the ModelOpt NVFP4 one.
  [[nodiscard]] const QuantizationConfig& quant_config() const noexcept { return *quant_; }
  // Release a FusedMoE-layout tensor to its quant method (seam (c)).
  [[nodiscard]] at::Tensor take(const std::string& name);

 private:
  // This rank's routed experts (+ fused shared slot) under options_.ep_size.
  [[nodiscard]] ExpertPartition expert_partition() const;
  void add_plain(const std::string& name, std::vector<std::int64_t> shape, at::ScalarType dtype);
  void add_linear(const std::string& name, std::unique_ptr<LinearBase> layer);
  void add_layer(std::int64_t layer);
  // ModelOpt NVFP4 routed experts (BF16 for the NEXTN layer).
  void add_nvfp4_experts(const std::string& mlp, const ExpertPartition& partition);
  void post_load();

  GlmMoeDsaConfig config_;
  Options options_;
  std::unique_ptr<QuantizationConfig> quant_;
  ModelWeights weights_;
  std::map<std::string, std::unique_ptr<LinearBase>> linears_;
  std::map<std::string, at::Tensor> tensors_;
  std::map<std::int64_t, at::Tensor> w_kc_, w_vc_;
  bool loaded_ = false;
};

}  // namespace qvac_grid
