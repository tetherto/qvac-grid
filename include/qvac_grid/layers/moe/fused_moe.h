#pragma once
#include <vector>
#include "qvac_grid/layers/moe/token_dispatcher.h"
#include "qvac_grid/model_loader/model_weights.h"
#include "qvac_grid/layers/moe/method_config.h"
#include <stdexcept>

namespace qvac_grid {
class FusedMoE;
// Gathered, prequantized MoE rows for the placeholder input they stand for.
struct PrequantizedMoeRows {
  const void *input = nullptr;
  std::int64_t rows = 0;
  std::vector<at::Tensor> parts;
  at::Tensor output;  // Optional [rows, hidden] BF16 buffer for the result.
};
inline PrequantizedMoeRows &prequantized_moe_rows() {
  thread_local PrequantizedMoeRows staged;
  return staged;
}

class FusedMoEMethodBase {
public:
  virtual ~FusedMoEMethodBase() = default;
  virtual TopKOutputFormat topk_output_format() const { return TopKOutputFormat::Standard; }
  virtual void create_weights(FusedMoE &) = 0;
  virtual void process_weights_after_loading(FusedMoE &) = 0;
  virtual void create_moe_runner(FusedMoE &, const MoeRunnerConfig &) = 0;
  // Bytes charged as resident at KV profiling for storage that native
  // preparation omits. The method owns its parameter layout and accounting.
  virtual std::int64_t omitted_resident_bytes() const { return 0; }
  virtual StandardCombineInput apply(FusedMoE &,
                                     const StandardDispatchOutput &) = 0;
  // FusedMoE::supports_deferred_finalize and the method's finalize kernel
  // (moe_finalize_fuse_shared).
  // Compiles every run-time kernel specialization a forward of up to
  // max_tokens tokens can launch, before serving.
  virtual void prepare_kernels(FusedMoE &, std::int64_t /*max_tokens*/) {}
  virtual bool supports_deferred_finalize() const { return false; }
  // Row-wise input quantization a DP row gather can carry:
  // byte tensors aligned with the input rows, empty when unsupported. apply()
  // takes the gathered parts from prequantized_moe_rows() for the matching input.
  virtual bool supports_prequantized_rows() const { return false; }
  virtual std::vector<at::Tensor> prequantize_rows(const at::Tensor &) const { return {}; }
  // The input quantization scale (one FP32 element) prequantized rows use. A
  // gather mixes ranks' rows, so every rank must quantize with the same scale:
  // set_prequant_input_scale replaces it (in place) with the agreed one.
  virtual at::Tensor prequant_input_scale() const { return {}; }
  virtual void set_prequant_input_scale(const at::Tensor &) {}
  // Whether a deferred-finalize forward of `slots` routed slots gathers the
  // local expert IDs itself (StandardDispatchOutput::local_expert_table).
  virtual bool maps_local_experts(std::int64_t /*slots*/) const { return false; }
  // Whether the method's kernel takes the global expert IDs and its own local
  // offset: the dispatcher then leaves its local IDs out.
  virtual bool takes_global_experts() const { return false; }
  // w13 weights and block scales load as [up; gate].
  virtual bool load_up_proj_weight_first() const { return false; }
  virtual at::Tensor finalize_deferred(const DeferredFinalizeOutput &,
                                       const at::Tensor & /*shared_output*/) {
    throw std::logic_error("MoE method does not support deferred finalize");
  }
  // The same finalize into caller storage of the shared output's shape (for
  // example a consumed input slice). A method that cannot write there returns
  // a new tensor, so callers must use the returned tensor.
  virtual at::Tensor finalize_deferred_into(const DeferredFinalizeOutput &output,
                                            const at::Tensor &shared_output,
                                            const at::Tensor & /*destination*/) {
    return finalize_deferred(output, shared_output);
  }
};
// One device-local layer with the shared standard dispatcher; the model owns
// its parallel-group collective and shared-expert stream join.
class FusedMoE {
public:
  static std::vector<ExpertParamsMapping> make_expert_params_mapping(
      const std::string& gate, const std::string& down, const std::string& up,
      std::int64_t num_experts) {
    std::vector<ExpertParamsMapping> result;
    for (std::int64_t expert = 0; expert < num_experts; ++expert)
      for (const auto& [shard, projection] :
           std::vector<std::pair<std::string, std::string>>{
               {"w1", gate}, {"w2", down}, {"w3", up}})
        result.push_back({shard == "w2" ? "experts.w2_" : "experts.w13_",
                          "experts." + std::to_string(expert) + "." + projection + ".",
                          expert, shard});
    return result;
  }
  // Canonical [local experts, output, input] checkpoint storage. Packed
  // weights and block scales shard in their own stored units.
  static void weight_loader(Parameter& param, const at::Tensor& source,
                            const std::string& shard, std::int64_t expert,
                            std::int64_t first_expert, std::int64_t tp_rank,
                            std::int64_t tp_size, bool reverse_gate_up = false) {
    if (shard != "w1" && shard != "w2" && shard != "w3")
      throw std::invalid_argument("FusedMoE: invalid expert shard " + shard);
    if (tp_size <= 0 || tp_rank < 0 || tp_rank >= tp_size)
      throw std::invalid_argument("FusedMoE: invalid tensor parallel rank");
    const auto local = expert - first_expert;
    if (local < 0 || local >= param.data.size(0)) return;
    auto destination = param.data.select(0, local);
    if (shard != "w2") {
      if (destination.size(0) % 2)
        throw std::invalid_argument("FusedMoE: odd gate/up storage");
      const auto half = destination.size(0) / 2;
      const bool second = (shard == "w3") != reverse_gate_up;
      destination = destination.narrow(0, second ? half : 0, half);
    }
    auto value = source;
    if (destination.numel() == 1 && source.numel() == 1)
      value = source.reshape(destination.sizes());
    else {
      const auto dim = shard == "w2" ? 1 : 0;
      if (source.dim() != destination.dim() ||
          source.size(dim) != destination.size(dim) * tp_size)
        throw std::invalid_argument("FusedMoE: incompatible expert partition");
      value = source.narrow(dim, tp_rank * destination.size(dim), destination.size(dim));
    }
    if (value.sizes() != destination.sizes())
      throw std::invalid_argument("FusedMoE: expert weight shape mismatch");
    destination.copy_(value);
  }
  static void register_expert_parameter(
      ModelWeights& registry, const std::string& name, at::Tensor& tensor,
      std::int64_t first, std::int64_t tp_rank = 0, std::int64_t tp_size = 1,
      bool reverse = false) {
    registry.add(name, tensor);
    const bool down = name.find(".w2_") != std::string::npos;
    std::vector<LoadedShardId> required;
    for (std::int64_t expert = first; expert < first + tensor.size(0); ++expert)
      for (const auto& shard : down ? std::vector<std::string>{"w2"}
                                    : std::vector<std::string>{"w1", "w3"})
        required.emplace_back(std::to_string(expert) + ":" + shard);
    registry.require_shards(name, std::move(required));
    registry.expert_weight_loaders[registry.name_mapper(name)] =
        [first, tp_rank, tp_size, reverse](Parameter& param, const at::Tensor& source,
                                         const std::string& shard, std::int64_t expert) {
          weight_loader(param, source, shard, expert, first, tp_rank, tp_size, reverse);
        };
  }
  FusedMoE(MoeRunnerConfig config,
           std::unique_ptr<FusedMoEMethodBase> quant_method,
           at::Tensor local_expert_mapping = {});
  FusedMoE(MoeRunnerConfig config, const QuantizationConfig* quant_config,
           std::string_view prefix, MoeMethodConfig method_config,
           at::Tensor local_expert_mapping = {});
  const MoeMethodConfig& method_config() const;
  void process_weights_after_loading();
  at::Tensor forward(const at::Tensor &hidden_states,
                     const TopKOutput &topk_output);
  at::Tensor forward(const at::Tensor &hidden_states, const StandardTopKOutput &topk_output) {
    return forward(hidden_states, TopKOutput(topk_output));
  }
  // The method receives its usual routing format and returns uncombined expert
  // rows, weights and an inverse permutation for the shared-output finalize.
  void prepare_kernels(std::int64_t max_tokens) { quant_method_->prepare_kernels(*this, max_tokens); }
  // FusedMoE.forward_deferred_finalize returns the runner's unfinalized
  // triple in its top-k format. finalize_deferred adds the shared output.
  bool supports_deferred_finalize() const { return quant_method_->supports_deferred_finalize(); }
  FusedMoEMethodBase& quant_method() const { return *quant_method_; }
  bool supports_prequantized_rows() const { return quant_method_->supports_prequantized_rows(); }
  std::vector<at::Tensor> prequantize_rows(const at::Tensor &x) const { return quant_method_->prequantize_rows(x); }
  at::Tensor prequant_input_scale() const { return quant_method_->prequant_input_scale(); }
  void set_prequant_input_scale(const at::Tensor &a) const { quant_method_->set_prequant_input_scale(a); }
  DeferredFinalizeOutput forward_deferred_finalize(const at::Tensor &hidden_states,
                                                   const TopKOutput &topk_output);
  at::Tensor finalize_deferred(const DeferredFinalizeOutput &output,
                               const at::Tensor &shared_output) {
    return quant_method_->finalize_deferred(output, shared_output);
  }
  at::Tensor finalize_deferred_into(const DeferredFinalizeOutput &output,
                                    const at::Tensor &shared_output, const at::Tensor &destination) {
    return quant_method_->finalize_deferred_into(output, shared_output, destination);
  }
  TopKOutputFormat topk_output_format() const { return quant_method_->topk_output_format(); }
  bool load_up_proj_weight_first() const {
    return config_.is_gated && quant_method_->load_up_proj_weight_first();
  }
  const MoeRunnerConfig &config() const { return config_; }
  // dispatcher.local_expert_mapping: defined only under expert parallelism.
  const at::Tensor &local_expert_mapping() const { return dispatcher_.local_expert_mapping(); }
  std::int64_t omitted_resident_bytes() const {
    return quant_method_->omitted_resident_bytes();
  }
  at::Tensor w13_weight, w2_weight, w13_weight_scale, w2_weight_scale;
  at::Tensor w13_blockscale_swizzled, w2_blockscale_swizzled;
  at::Tensor workspace;
  at::Tensor w13_weight_scale_2, w2_weight_scale_2;
  at::Tensor w13_input_scale, w2_input_scale;

private:
  void initialize(at::Tensor local_expert_mapping);
  void check_standard(const at::Tensor &hidden, const StandardTopKOutput &routing) const;
  void check_bypassed(const at::Tensor &hidden, const BypassedTopKOutput &routing) const;
  const MoeMethodConfig* method_config_ = nullptr;
  MoeRunnerConfig config_;
  std::unique_ptr<FusedMoEMethodBase> quant_method_;
  StandardDispatcher dispatcher_;
  bool ready_ = false;
};
} // namespace qvac_grid
