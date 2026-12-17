#pragma once

#include <ATen/ATen.h>

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace qvac_grid {

// The shard id a model's stacked_params_mapping passes to a weight loader:
// none (the tensor is the whole fused parameter), an output index
// (MergedColumnParallelLinear), "q"/"k"/"v" (QKVParallelLinear) or a tuple of
// output indices (one checkpoint tensor holding several merged outputs).
using LoadedShardId =
    std::variant<std::monostate, std::int64_t, std::string, std::vector<std::int64_t>>;

class Parameter;
// param.weight_loader(param, loaded_weight[, loaded_shard_id]).
using WeightLoader =
    std::function<void(Parameter&, const at::Tensor&, const LoadedShardId&)>;

// torch.nn.Parameter plus the set_weight_attrs attributes the linear loaders
// read.
class Parameter {
 public:
  explicit Parameter(at::Tensor data) : data(std::move(data)) {}
  virtual ~Parameter() = default;
  Parameter(const Parameter&) = delete;
  Parameter& operator=(const Parameter&) = delete;

  at::Tensor data;
  std::optional<std::int64_t> input_dim;
  std::optional<std::int64_t> output_dim;
  // create_weights supplied initialized storage, safe when absent.
  bool has_initial_value = false;
  bool needs_scalar_to_array = false;
  bool is_metadata = false;
  bool ignore_warning = false;
  // BlockQuantScaleParameter whose blocks are stored per row (UE8M0).
  bool format_ue8m0 = false;
  WeightLoader weight_loader;
};

// The keyword arguments of load_merged_column_weight / load_qkv_weight.
struct ShardLoad {
  LoadedShardId shard_id;
  std::optional<std::int64_t> shard_offset;
  std::optional<std::int64_t> shard_size;
  std::int64_t tp_rank = 0;
  bool use_presharded_weights = false;
  // load_qkv_weight's num_heads: the KV head replica count.
  std::int64_t num_heads = 1;
};

// BasevLLMParameter and its subclasses. The column and row parameter kinds
// (_ColumnvLLMParameter, RowvLLMParameter) are expressed by is_column() /
// is_row(), which select the column and row loading rules.
class BasevLLMParameter : public Parameter {
 public:
  BasevLLMParameter(at::Tensor data, WeightLoader loader);

  virtual void load_column_parallel_weight(const at::Tensor& loaded_weight,
                                           std::int64_t tp_rank,
                                           bool use_presharded_weights);
  virtual void load_row_parallel_weight(const at::Tensor& loaded_weight,
                                        std::int64_t tp_rank,
                                        bool use_presharded_weights);
  virtual void load_merged_column_weight(const at::Tensor& loaded_weight,
                                         const ShardLoad& shard);
  virtual void load_qkv_weight(const at::Tensor& loaded_weight, const ShardLoad& shard);

  // isinstance(param, _ColumnvLLMParameter) / isinstance(param, RowvLLMParameter).
  [[nodiscard]] virtual bool is_column() const noexcept { return false; }
  [[nodiscard]] virtual bool is_row() const noexcept { return false; }

 protected:
  void assert_and_load(const at::Tensor& loaded_weight);
  void column_load_column_parallel_weight(at::Tensor loaded_weight, std::int64_t tp_rank,
                                          bool use_presharded_weights);
  void column_load_merged_column_weight(at::Tensor loaded_weight, const ShardLoad& shard);
  void column_load_qkv_weight(at::Tensor loaded_weight, const ShardLoad& shard);
  void row_load_row_parallel_weight(at::Tensor loaded_weight, std::int64_t tp_rank,
                                    bool use_presharded_weights);
};

// RowvLLMParameter: row-parallel loading along input_dim.
class RowvLLMParameter : public BasevLLMParameter {
 public:
  RowvLLMParameter(at::Tensor data, std::int64_t input_dim, WeightLoader loader);
  void load_row_parallel_weight(const at::Tensor& loaded_weight, std::int64_t tp_rank,
                                bool use_presharded_weights) override;
  [[nodiscard]] bool is_row() const noexcept override { return true; }
};

// _ColumnvLLMParameter + RowvLLMParameter: weights and grouped/block scales.
class ColumnRowvLLMParameter : public BasevLLMParameter {
 public:
  ColumnRowvLLMParameter(at::Tensor data, std::int64_t input_dim, std::int64_t output_dim,
                         WeightLoader loader);
  void load_column_parallel_weight(const at::Tensor& loaded_weight, std::int64_t tp_rank,
                                   bool use_presharded_weights) override;
  void load_row_parallel_weight(const at::Tensor& loaded_weight, std::int64_t tp_rank,
                                bool use_presharded_weights) override;
  void load_merged_column_weight(const at::Tensor& loaded_weight,
                                 const ShardLoad& shard) override;
  void load_qkv_weight(const at::Tensor& loaded_weight, const ShardLoad& shard) override;
  [[nodiscard]] bool is_column() const noexcept override { return true; }
  [[nodiscard]] bool is_row() const noexcept override { return true; }
};

class ModelWeightParameter final : public ColumnRowvLLMParameter {
  using ColumnRowvLLMParameter::ColumnRowvLLMParameter;
};
class GroupQuantScaleParameter final : public ColumnRowvLLMParameter {
  using ColumnRowvLLMParameter::ColumnRowvLLMParameter;
};
class BlockQuantScaleParameter final : public ColumnRowvLLMParameter {
  using ColumnRowvLLMParameter::ColumnRowvLLMParameter;
};

// _ColumnvLLMParameter only: per-channel scales.
class ChannelQuantScaleParameter final : public BasevLLMParameter {
 public:
  ChannelQuantScaleParameter(at::Tensor data, std::int64_t output_dim, WeightLoader loader);
  void load_column_parallel_weight(const at::Tensor& loaded_weight, std::int64_t tp_rank,
                                   bool use_presharded_weights) override;
  void load_merged_column_weight(const at::Tensor& loaded_weight,
                                 const ShardLoad& shard) override;
  void load_qkv_weight(const at::Tensor& loaded_weight, const ShardLoad& shard) override;
  [[nodiscard]] bool is_column() const noexcept override { return true; }
};

// One scale per logical matrix of a fused layer (q/k/v, gate/up): loads
// into data[shard_id]; column and row loads copy the whole tensor.
class PerTensorScaleParameter final : public BasevLLMParameter {
 public:
  using BasevLLMParameter::BasevLLMParameter;
  void load_column_parallel_weight(const at::Tensor& loaded_weight, std::int64_t tp_rank,
                                   bool use_presharded_weights) override;
  void load_row_parallel_weight(const at::Tensor& loaded_weight, std::int64_t tp_rank,
                                bool use_presharded_weights) override;
  void load_merged_column_weight(const at::Tensor& loaded_weight,
                                 const ShardLoad& shard) override;
  void load_qkv_weight(const at::Tensor& loaded_weight, const ShardLoad& shard) override;

 private:
  void load_into_shard_id(at::Tensor loaded_weight, const LoadedShardId& shard_id);
};

// Copy forbidding downcasts (bf16/fp16 and all FP8 types share a rank).
void copy_with_check(at::Tensor& target, const at::Tensor& loaded_weight);

// Narrow, zero-padding the part past the end of `loaded_weight`.
[[nodiscard]] at::Tensor pad_or_narrow_weight(const at::Tensor& loaded_weight,
                                              std::int64_t input_dim, std::int64_t start_idx,
                                              std::int64_t shard_size);

}  // namespace qvac_grid
