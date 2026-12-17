#pragma once

#include "qvac_grid/layers/parameter.h"
#include "qvac_grid/layers/quantization/quantization_config.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"

#include <ATen/ATen.h>

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace qvac_grid {

class AutotuneTable;
class PackageKernels;
class Bf16GemmDispatcher;
class PackageBf16Gemm;
class NcclGroup;

// The rank and size of a linear layer's partition group: a resolved group, a
// logical partition owned before distributed initialization or a replicated
// layer reduces to this pair. The default is "replicated" (no group: rank 0
// of 1).
struct LinearParallelGroup {
  std::int64_t rank_in_group = 0;
  std::int64_t world_size = 1;
  // Resolved GroupCoordinator, when constructed after distributed startup.
  // Logical weight-only partitions leave this empty. Model constructors bind
  // attention projections to attention TP and MLP projections to parent TP.
  std::shared_ptr<NcclGroup> communicator;
};

// The module class a layer stands for, which quantization configs test when
// they choose a method: LinearBase, ParallelLMHead or VocabParallelEmbedding.
enum class LayerKind { Linear, ParallelLMHead, VocabParallelEmbedding };

// The layer owns its parameters (register_parameter) and its quant_method,
// which the quantization config chooses for `prefix` (UnquantizedLinearMethod
// without a config). Weights load through each parameter's weight_loader, as
// the model's load_weights drives them; process_weights_after_loading then
// lets the method convert them.
//
// Parallel layers use their resolved communicator. Legacy logical TP
// partitions resolve the process TP group initialized by ModelRunner when
// they need a collective; loading still works before initialization.
class LinearBase {
 public:
  virtual ~LinearBase() = default;
  LinearBase(const LinearBase&) = delete;
  LinearBase& operator=(const LinearBase&) = delete;

  [[nodiscard]] std::int64_t input_size() const noexcept { return input_size_; }
  [[nodiscard]] std::int64_t output_size() const noexcept { return output_size_; }
  [[nodiscard]] bool skip_bias_add() const noexcept { return skip_bias_add_; }
  [[nodiscard]] at::ScalarType params_dtype() const noexcept { return params_dtype_; }
  [[nodiscard]] const at::Device& device() const noexcept { return device_; }
  [[nodiscard]] const std::string& prefix() const noexcept { return prefix_; }
  [[nodiscard]] const QuantizationConfig* quant_config() const noexcept {
    return quant_config_;
  }
  [[nodiscard]] const LinearParallelGroup& tp_group() const noexcept { return tp_group_; }
  [[nodiscard]] LayerKind kind() const noexcept { return kind_; }
  // The kernel package and autotune table quantized methods run with; null
  // for layers that only load weights.
  [[nodiscard]] const PackageKernels* kernels() const noexcept { return kernels_; }
  [[nodiscard]] const AutotuneTable* tuning() const noexcept { return tuning_; }
  [[nodiscard]] LinearMethodBase& quant_method() { return *quant_method_; }
  [[nodiscard]] const LinearMethodBase& quant_method() const { return *quant_method_; }

  // Registers `parameter` as `name`; a null parameter registers None (bias).
  void register_parameter(const std::string& name, std::unique_ptr<Parameter> parameter);
  // getattr(layer, name, None).
  [[nodiscard]] Parameter* parameter(std::string_view name) const;
  // getattr(layer, name), throwing when missing or None.
  [[nodiscard]] Parameter& param(std::string_view name) const;
  [[nodiscard]] std::vector<std::string> parameter_names() const;
  [[nodiscard]] const std::optional<at::Tensor> bias() const;

  // The loader create_weights binds to the method's parameters:
  // weight_loader_v2 for methods in WEIGHT_LOADER_V2_SUPPORTED, else
  // weight_loader.
  [[nodiscard]] virtual WeightLoader method_weight_loader();
  // self.weight_loader: the bias's loader, and ReplicatedLinear's for all.
  [[nodiscard]] WeightLoader bound_weight_loader();
  virtual void weight_loader(Parameter& param, const at::Tensor& loaded_weight,
                             const LoadedShardId& loaded_shard_id) = 0;
  virtual void weight_loader_v2(BasevLLMParameter& param, const at::Tensor& loaded_weight,
                                const LoadedShardId& loaded_shard_id);

  void process_weights_after_loading() { quant_method_->process_weights_after_loading(*this); }

  // forward(x) -> output, with the bias added unless skip_bias_add.
  [[nodiscard]] virtual at::Tensor forward(const at::Tensor& x) const;

  // Attributes a method's create_weights sets on the layer.
  std::vector<std::int64_t> logical_widths;
  std::int64_t input_size_per_partition = 0;
  std::int64_t output_size_per_partition = 0;

 protected:
  LinearBase(std::int64_t input_size, std::int64_t output_size, bool skip_bias_add,
             at::ScalarType params_dtype, const QuantizationConfig* quant_config,
             std::string prefix, at::Device device, LinearParallelGroup tp_group,
             const PackageKernels* kernels = nullptr, const AutotuneTable* tuning = nullptr,
             LayerKind kind = LayerKind::Linear);

  void create_bias(std::int64_t rows, bool zeros);
  [[nodiscard]] at::TensorOptions param_options(at::ScalarType type) const {
    return at::TensorOptions().device(device_).dtype(type);
  }

  std::int64_t input_size_;
  std::int64_t output_size_;
  bool skip_bias_add_;
  at::ScalarType params_dtype_;
  const QuantizationConfig* quant_config_;
  std::string prefix_;
  at::Device device_;
  LinearParallelGroup tp_group_;
  LayerKind kind_;
  const PackageKernels* kernels_;
  const AutotuneTable* tuning_;
  bool use_presharded_weights_ = false;
  std::unique_ptr<LinearMethodBase> quant_method_;

 private:
  std::map<std::string, std::unique_ptr<Parameter>, std::less<>> parameters_;
};

struct LinearOptions {
  bool bias = true;
  bool skip_bias_add = false;
  at::ScalarType params_dtype = at::kBFloat16;
  const QuantizationConfig* quant_config = nullptr;
  std::string prefix;
  at::Device device = at::Device(at::kCPU);
  LinearParallelGroup tp_group;
  bool use_presharded_weights = false;
  const PackageKernels* kernels = nullptr;
  const AutotuneTable* tuning = nullptr;
};

// ReplicatedLinear: the full weight on every rank.
class ReplicatedLinear final : public LinearBase {
 public:
  ReplicatedLinear(std::int64_t input_size, std::int64_t output_size, LinearOptions options);
  void weight_loader(Parameter& param, const at::Tensor& loaded_weight,
                     const LoadedShardId& loaded_shard_id) override;
  // ReplicatedLinear binds weight_loader for every method.
  [[nodiscard]] WeightLoader method_weight_loader() override { return bound_weight_loader(); }
};

// ColumnParallelLinear: the output dimension split across ranks.
class ColumnParallelLinear : public LinearBase {
 public:
  ColumnParallelLinear(std::int64_t input_size, std::int64_t output_size, LinearOptions options,
                       bool gather_output = false);
  void weight_loader(Parameter& param, const at::Tensor& loaded_weight,
                     const LoadedShardId& loaded_shard_id) override;
  void weight_loader_v2(BasevLLMParameter& param, const at::Tensor& loaded_weight,
                        const LoadedShardId& loaded_shard_id) override;
  [[nodiscard]] at::Tensor forward(const at::Tensor& x) const override;
  [[nodiscard]] const std::vector<std::int64_t>& output_sizes() const noexcept {
    return output_sizes_;
  }
  [[nodiscard]] const std::vector<std::int64_t>& output_partition_sizes() const noexcept {
    return output_partition_sizes_;
  }

 protected:
  struct Uninitialized {};
  explicit ColumnParallelLinear(Uninitialized, LinearOptions options, std::int64_t input_size,
                                std::int64_t output_size);
  void initialize_partition(bool bias, bool gather_output);

  std::vector<std::int64_t> output_sizes_;
  std::vector<std::int64_t> output_partition_sizes_;
  bool gather_output_ = false;
};

// MergedColumnParallelLinear: several column-parallel outputs (gate/up, GDN's
// qkvz) stored as one weight, each output split per rank.
class MergedColumnParallelLinear final : public ColumnParallelLinear {
 public:
  MergedColumnParallelLinear(std::int64_t input_size, std::vector<std::int64_t> output_sizes,
                             LinearOptions options, bool gather_output = false);
  void weight_loader(Parameter& param, const at::Tensor& loaded_weight,
                     const LoadedShardId& loaded_shard_id) override;
  void weight_loader_v2(BasevLLMParameter& param, const at::Tensor& loaded_weight,
                        const LoadedShardId& loaded_shard_id) override;

 private:
  void load_fused_module_from_checkpoint(BasevLLMParameter& param,
                                         const at::Tensor& loaded_weight,
                                         const std::vector<std::int64_t>& output_sizes);
  void load_merged_block_scale(BasevLLMParameter& param, const at::Tensor& loaded_weight);
};

// QKVParallelLinear: q, k and v projections, heads split per rank; KV heads
// are replicated when the KV group is larger than the KV heads.
class QKVParallelLinear final : public ColumnParallelLinear {
 public:
  QKVParallelLinear(std::int64_t hidden_size, std::int64_t head_size,
                    std::int64_t total_num_heads, std::optional<std::int64_t> total_num_kv_heads,
                    LinearOptions options, std::optional<std::int64_t> v_head_size = std::nullopt,
                    std::optional<LinearParallelGroup> kv_tp_group = std::nullopt);
  void weight_loader(Parameter& param, const at::Tensor& loaded_weight,
                     const LoadedShardId& loaded_shard_id) override;
  void weight_loader_v2(BasevLLMParameter& param, const at::Tensor& loaded_weight,
                        const LoadedShardId& loaded_shard_id) override;

  [[nodiscard]] std::int64_t num_heads() const noexcept { return num_heads_; }
  [[nodiscard]] std::int64_t num_kv_heads() const noexcept { return num_kv_heads_; }
  [[nodiscard]] std::int64_t num_kv_head_replicas() const noexcept {
    return num_kv_head_replicas_;
  }

 private:
  struct Sizes {
    std::int64_t num_heads, num_kv_heads, num_kv_head_replicas, v_head_size, output_size;
  };
  QKVParallelLinear(std::int64_t hidden_size, std::int64_t head_size,
                    std::int64_t total_num_heads, std::int64_t total_num_kv_heads,
                    LinearOptions options, Sizes sizes, LinearParallelGroup kv_tp_group);
  [[nodiscard]] std::int64_t shard_offset(std::string_view shard_id) const;
  [[nodiscard]] std::int64_t shard_size(std::string_view shard_id) const;
  void load_fused_module_from_checkpoint(BasevLLMParameter& param,
                                         const at::Tensor& loaded_weight);
  void load_qkv_block_scale(BasevLLMParameter& param, const at::Tensor& loaded_weight);

  std::int64_t hidden_size_;
  std::int64_t head_size_;
  std::int64_t v_head_size_;
  std::int64_t total_num_heads_;
  std::int64_t total_num_kv_heads_;
  std::int64_t num_heads_;
  std::int64_t num_kv_heads_;
  std::int64_t num_kv_head_replicas_;
  LinearParallelGroup kv_tp_group_;
};

// RowParallelLinear: the input dimension split across ranks; the rank's
// partial output is reduced when reduce_results is set.
class RowParallelLinear final : public LinearBase {
 public:
  RowParallelLinear(std::int64_t input_size, std::int64_t output_size, LinearOptions options,
                    bool input_is_parallel = true, bool reduce_results = true);
  void weight_loader(Parameter& param, const at::Tensor& loaded_weight,
                     const LoadedShardId& loaded_shard_id) override;
  void weight_loader_v2(BasevLLMParameter& param, const at::Tensor& loaded_weight,
                        const LoadedShardId& loaded_shard_id) override;
  [[nodiscard]] at::Tensor forward(const at::Tensor& x) const override;
  [[nodiscard]] at::Tensor forward(const at::Tensor& x, bool skip_all_reduce) const;

 private:
  bool input_is_parallel_;
  bool reduce_results_;
};

// One row of a model's stacked_params_mapping for one layer: the checkpoint
// module whose tensors load into the layer, and the shard id they carry
// ("model...self_attn.q_proj" -> qkv_proj with "q").
struct StackedParam {
  std::string checkpoint_module;
  LoadedShardId shard_id;
};

// Unquantized merged sharded outputs followed by replicated outputs.
// Replicated rows occur once on each rank, after the local rows.
class MergedColumnParallelRepeatedLinear final : public LinearBase {
 public:
  MergedColumnParallelRepeatedLinear(std::int64_t input_size,
      std::vector<std::int64_t> column_output_sizes,
      std::vector<std::int64_t> repeated_output_sizes, LinearOptions options);
  void weight_loader(Parameter&, const at::Tensor&, const LoadedShardId&) override;
  const std::vector<std::int64_t>& output_partition_sizes() const noexcept { return sizes_; }
 private:
  std::size_t num_column_parallel_;
  std::vector<std::int64_t> sizes_;
};

// Independent batched column projections. This is not quantized and the batch
// axis is never sharded.
class ColumnParallelBatchedLinear final {
 public:
  ColumnParallelBatchedLinear(std::int64_t batch, std::int64_t input_size,
      std::int64_t output_size, at::ScalarType dtype,
      LinearParallelGroup group = {}, at::Device device = at::Device(at::kCPU));
  Parameter& weight() noexcept { return weight_; }
  at::Tensor forward(const at::Tensor& input) const;
 private:
  LinearParallelGroup group_;
  Parameter weight_;
};

// Standalone layer loading for fixtures and callers not yet migrated to
// model-level iteration: every checkpoint tensor <module>.<parameter> loads
// through that parameter's weight_loader, then the layer runs
// process_weights_after_loading. A module without a weight is rejected.
void load_weights(LinearBase& layer, TorchCheckpoint& checkpoint,
                  const std::vector<StackedParam>& mapping);

// UnquantizedLinearMethod: a params_dtype weight
// [sum(output_partition_sizes), input_size_per_partition] and the ordinary
// BF16 GEMM dispatch (CuTe on supported SM10x shapes, else F.linear, or the
// package module the tuning table records as bit-identical to it for the
// exact shape).
class UnquantizedLinearMethod final : public LinearMethodBase {
 public:
  void create_weights(LinearBase& layer, std::int64_t input_size_per_partition,
                      const std::vector<std::int64_t>& output_partition_sizes,
                      std::int64_t input_size, std::int64_t output_size,
                      at::ScalarType params_dtype) override;
  [[nodiscard]] at::Tensor apply(const LinearBase& layer, const at::Tensor& x,
                                 const std::optional<at::Tensor>& bias) const override;
  [[nodiscard]] std::string_view name() const noexcept override {
    return "UnquantizedLinearMethod";
  }
  // The package module the tuning table records for this exact shape
  // (bit-identical to F.linear), or nullopt. For callers that bypass the
  // CuTe dispatch but should still take the table's choice.
  [[nodiscard]] std::optional<at::Tensor> apply_package_gemm(
      const LinearBase& layer, const at::Tensor& x, const std::optional<at::Tensor>& bias) const;
 private:
  std::shared_ptr<Bf16GemmDispatcher> bf16_gemm_;
  std::shared_ptr<PackageBf16Gemm> package_gemm_;
};

// UnquantizedEmbeddingMethod: the vocabulary layers' weight, F.linear for the
// LM head and F.embedding for lookups.
class UnquantizedEmbeddingMethod final : public LinearMethodBase {
 public:
  void create_weights(LinearBase& layer, std::int64_t input_size_per_partition,
                      const std::vector<std::int64_t>& output_partition_sizes,
                      std::int64_t input_size, std::int64_t output_size,
                      at::ScalarType params_dtype) override;
  [[nodiscard]] at::Tensor apply(const LinearBase& layer, const at::Tensor& x,
                                 const std::optional<at::Tensor>& bias) const override;
  [[nodiscard]] at::Tensor embedding(const LinearBase& layer, const at::Tensor& input) const;
  [[nodiscard]] std::string_view name() const noexcept override {
    return "UnquantizedEmbeddingMethod";
  }
};

}  // namespace qvac_grid
