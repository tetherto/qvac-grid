#include "qvac_grid/layers/parameter.h"

#include <sstream>
#include <stdexcept>

namespace qvac_grid {
namespace {

std::string shape_string(const at::Tensor& tensor) {
  std::ostringstream out;
  out << tensor.sizes();
  return out.str();
}

void assert_same_shape(const at::Tensor& param, const at::Tensor& loaded,
                       const char* operation) {
  if (param.sizes() != loaded.sizes())
    throw std::runtime_error(std::string(operation) + ": param_data.shape=" +
                             shape_string(param) + " != loaded_weight.shape=" +
                             shape_string(loaded));
}

// Precision rank of a dtype: copies may not go to a lower rank.
std::optional<int> dtype_rank(at::ScalarType type) {
  switch (type) {
    case at::kFloat8_e4m3fn:
    case at::kFloat8_e4m3fnuz:
    case at::kFloat8_e5m2:
    case at::kFloat8_e5m2fnuz:
    case at::kFloat8_e8m0fnu:
      return 0;
    case at::kHalf:
    case at::kBFloat16:
      return 1;
    case at::kFloat:
      return 2;
    case at::kDouble:
      return 3;
    default:
      return std::nullopt;
  }
}

std::int64_t required(const std::optional<std::int64_t>& value, const char* name) {
  if (!value) throw std::logic_error(std::string("weight loader is missing ") + name);
  return *value;
}

}  // namespace

void copy_with_check(at::Tensor& target, const at::Tensor& loaded_weight) {
  assert_same_shape(target, loaded_weight, "copy_with_check");
  if (target.scalar_type() != loaded_weight.scalar_type()) {
    const auto target_rank = dtype_rank(target.scalar_type());
    const auto loaded_rank = dtype_rank(loaded_weight.scalar_type());
    if (!target_rank || !loaded_rank)
      throw std::invalid_argument(std::string("Unsupported copy between dtypes: ") +
                                  c10::toString(target.scalar_type()) + ", " +
                                  c10::toString(loaded_weight.scalar_type()));
    // SGLANG_QUANT_ALLOW_DOWNCASTING is not supported: downcasts are rejected.
    if (*target_rank < *loaded_rank)
      throw std::invalid_argument(std::string("Downcasting not allowed: ") +
                                  c10::toString(target.scalar_type()) + " <- " +
                                  c10::toString(loaded_weight.scalar_type()));
  }
  target.copy_(loaded_weight);
}

at::Tensor pad_or_narrow_weight(const at::Tensor& loaded_weight, std::int64_t input_dim,
                                std::int64_t start_idx, std::int64_t shard_size) {
  const auto valid_size = std::max<std::int64_t>(loaded_weight.size(input_dim) - start_idx, 0);
  auto pad_shape = loaded_weight.sizes().vec();
  if (valid_size > 0) {
    const auto loaded_slice = loaded_weight.narrow(input_dim, start_idx, valid_size);
    pad_shape[input_dim] = shard_size - valid_size;
    return at::cat({loaded_slice, at::zeros(pad_shape, loaded_weight.options())}, input_dim);
  }
  pad_shape[input_dim] = shard_size;
  return at::zeros(pad_shape, loaded_weight.options());
}

BasevLLMParameter::BasevLLMParameter(at::Tensor data, WeightLoader loader)
    : Parameter(std::move(data)) {
  weight_loader = std::move(loader);
}

void BasevLLMParameter::assert_and_load(const at::Tensor& loaded_weight) {
  assert_same_shape(data, loaded_weight, "BasevLLMParameter");
  data.copy_(loaded_weight);
}

void BasevLLMParameter::load_column_parallel_weight(const at::Tensor& loaded_weight,
                                                    std::int64_t, bool) {
  assert_and_load(loaded_weight);
}

void BasevLLMParameter::load_row_parallel_weight(const at::Tensor& loaded_weight,
                                                 std::int64_t, bool) {
  assert_and_load(loaded_weight);
}

void BasevLLMParameter::load_merged_column_weight(const at::Tensor& loaded_weight,
                                                  const ShardLoad&) {
  assert_and_load(loaded_weight);
}

void BasevLLMParameter::load_qkv_weight(const at::Tensor& loaded_weight, const ShardLoad&) {
  assert_and_load(loaded_weight);
}

void BasevLLMParameter::column_load_column_parallel_weight(at::Tensor loaded_weight,
                                                           std::int64_t tp_rank,
                                                           bool use_presharded_weights) {
  const auto dim = required(output_dim, "output_dim");
  if (!use_presharded_weights) {
    const auto shard_size = data.size(dim);
    loaded_weight = loaded_weight.narrow(dim, tp_rank * shard_size, shard_size);
  }
  copy_with_check(data, loaded_weight);
}

void BasevLLMParameter::column_load_merged_column_weight(at::Tensor loaded_weight,
                                                         const ShardLoad& shard) {
  const auto dim = required(output_dim, "output_dim");
  const auto shard_offset = required(shard.shard_offset, "shard_offset");
  const auto shard_size = required(shard.shard_size, "shard_size");
  auto param_data = data.narrow(dim, shard_offset, shard_size);
  if (!shard.use_presharded_weights) {
    const auto start_idx = shard.tp_rank * shard_size;
    if (start_idx + shard_size > loaded_weight.size(dim))
      loaded_weight = pad_or_narrow_weight(loaded_weight, dim, start_idx, shard_size);
    else
      loaded_weight = loaded_weight.narrow(dim, start_idx, shard_size);
  }
  assert_same_shape(param_data, loaded_weight, "load_merged_column_weight");
  param_data.copy_(loaded_weight);
}

void BasevLLMParameter::column_load_qkv_weight(at::Tensor loaded_weight,
                                               const ShardLoad& shard) {
  const auto dim = required(output_dim, "output_dim");
  const auto shard_offset = required(shard.shard_offset, "shard_offset");
  const auto shard_size = required(shard.shard_size, "shard_size");
  const auto* name = std::get_if<std::string>(&shard.shard_id);
  const auto shard_id = name && *name == "q" ? shard.tp_rank : shard.tp_rank / shard.num_heads;
  auto param_data = data.narrow(dim, shard_offset, shard_size);
  if (!shard.use_presharded_weights)
    loaded_weight = loaded_weight.narrow(dim, shard_id * shard_size, shard_size);
  assert_same_shape(param_data, loaded_weight, "load_qkv_weight");
  param_data.copy_(loaded_weight);
}

void BasevLLMParameter::row_load_row_parallel_weight(at::Tensor loaded_weight,
                                                     std::int64_t tp_rank,
                                                     bool use_presharded_weights) {
  const auto dim = required(input_dim, "input_dim");
  if (!use_presharded_weights) {
    const auto shard_size = data.size(dim);
    const auto start_idx = tp_rank * shard_size;
    if (start_idx + shard_size > loaded_weight.size(dim))
      loaded_weight = pad_or_narrow_weight(loaded_weight, dim, start_idx, shard_size);
    else
      loaded_weight = loaded_weight.narrow(dim, start_idx, shard_size);
  }
  if (loaded_weight.dim() == 0) loaded_weight = loaded_weight.reshape({1});
  assert_same_shape(data, loaded_weight, "load_row_parallel_weight");
  data.copy_(loaded_weight);
}

RowvLLMParameter::RowvLLMParameter(at::Tensor data, std::int64_t input_dim,
                                   WeightLoader loader)
    : BasevLLMParameter(std::move(data), std::move(loader)) {
  this->input_dim = input_dim;
}

void RowvLLMParameter::load_row_parallel_weight(const at::Tensor& loaded_weight,
                                                std::int64_t tp_rank,
                                                bool use_presharded_weights) {
  row_load_row_parallel_weight(loaded_weight, tp_rank, use_presharded_weights);
}

ColumnRowvLLMParameter::ColumnRowvLLMParameter(at::Tensor data, std::int64_t input_dim,
                                               std::int64_t output_dim, WeightLoader loader)
    : BasevLLMParameter(std::move(data), std::move(loader)) {
  this->input_dim = input_dim;
  this->output_dim = output_dim;
}

void ColumnRowvLLMParameter::load_column_parallel_weight(const at::Tensor& loaded_weight,
                                                         std::int64_t tp_rank,
                                                         bool use_presharded_weights) {
  column_load_column_parallel_weight(loaded_weight, tp_rank, use_presharded_weights);
}

void ColumnRowvLLMParameter::load_row_parallel_weight(const at::Tensor& loaded_weight,
                                                      std::int64_t tp_rank,
                                                      bool use_presharded_weights) {
  row_load_row_parallel_weight(loaded_weight, tp_rank, use_presharded_weights);
}

void ColumnRowvLLMParameter::load_merged_column_weight(const at::Tensor& loaded_weight,
                                                       const ShardLoad& shard) {
  column_load_merged_column_weight(loaded_weight, shard);
}

void ColumnRowvLLMParameter::load_qkv_weight(const at::Tensor& loaded_weight,
                                             const ShardLoad& shard) {
  column_load_qkv_weight(loaded_weight, shard);
}

ChannelQuantScaleParameter::ChannelQuantScaleParameter(at::Tensor data,
                                                       std::int64_t output_dim,
                                                       WeightLoader loader)
    : BasevLLMParameter(std::move(data), std::move(loader)) {
  this->output_dim = output_dim;
}

void ChannelQuantScaleParameter::load_column_parallel_weight(const at::Tensor& loaded_weight,
                                                             std::int64_t tp_rank,
                                                             bool use_presharded_weights) {
  column_load_column_parallel_weight(loaded_weight, tp_rank, use_presharded_weights);
}

void ChannelQuantScaleParameter::load_merged_column_weight(const at::Tensor& loaded_weight,
                                                           const ShardLoad& shard) {
  column_load_merged_column_weight(loaded_weight, shard);
}

void ChannelQuantScaleParameter::load_qkv_weight(const at::Tensor& loaded_weight,
                                                 const ShardLoad& shard) {
  column_load_qkv_weight(loaded_weight, shard);
}

void PerTensorScaleParameter::load_column_parallel_weight(const at::Tensor& loaded_weight,
                                                          std::int64_t, bool) {
  assert_and_load(loaded_weight);
}

void PerTensorScaleParameter::load_row_parallel_weight(const at::Tensor& loaded_weight,
                                                       std::int64_t, bool) {
  assert_and_load(loaded_weight);
}

void PerTensorScaleParameter::load_merged_column_weight(const at::Tensor& loaded_weight,
                                                        const ShardLoad& shard) {
  load_into_shard_id(loaded_weight, shard.shard_id);
}

void PerTensorScaleParameter::load_qkv_weight(const at::Tensor& loaded_weight,
                                              const ShardLoad& shard) {
  load_into_shard_id(loaded_weight, shard.shard_id);
}

void PerTensorScaleParameter::load_into_shard_id(at::Tensor loaded_weight,
                                                 const LoadedShardId& shard_id) {
  std::int64_t index = 0;
  if (const auto* number = std::get_if<std::int64_t>(&shard_id)) {
    index = *number;
  } else if (const auto* name = std::get_if<std::string>(&shard_id)) {
    if (*name == "q") index = 0;
    else if (*name == "k") index = 1;
    else if (*name == "v") index = 2;
    else throw std::invalid_argument("PerTensorScaleParameter: unknown shard id " + *name);
  } else {
    throw std::invalid_argument("PerTensorScaleParameter: shard id must be an int or q/k/v");
  }
  // AutoFP8 scales have no shape; compressed-tensors scales do.
  if (loaded_weight.dim() != 0) {
    if (loaded_weight.size(0) != 1)
      throw std::runtime_error("PerTensorScaleParameter: loaded scale is not [1, ...]");
    loaded_weight = loaded_weight[0];
  }
  auto param_data = data[index];
  assert_same_shape(param_data, loaded_weight, "PerTensorScaleParameter");
  param_data.copy_(loaded_weight);
}

}  // namespace qvac_grid
