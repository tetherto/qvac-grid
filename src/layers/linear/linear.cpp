#include "qvac_grid/layers/linear/linear.h"
#include "qvac_grid/kernels/batch_invariant_ops.h"
#include "qvac_grid/layers/linear/bf16_gemm.h"
#include "qvac_grid/layers/linear/package_bf16_gemm.h"
#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/distributed/parallel_state.h"

#include <algorithm>
#include <array>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <tuple>

namespace qvac_grid {
namespace {

std::shared_ptr<NcclGroup> collective_group(const LinearParallelGroup& partition) {
  auto group = partition.communicator ? partition.communicator : get_tp_group();
  if (group->rank() != partition.rank_in_group || group->world_size() != partition.world_size)
    throw std::invalid_argument("linear partition does not match its collective group");
  return group;
}

std::int64_t divide(std::int64_t numerator, std::int64_t denominator) {
  if (denominator <= 0 || numerator % denominator != 0)
    throw std::invalid_argument(std::to_string(numerator) + " is not divisible by " +
                                std::to_string(denominator));
  return numerator / denominator;
}

std::string shape_string(const at::Tensor& tensor) {
  std::ostringstream out;
  out << tensor.sizes();
  return out.str();
}

void assert_same_shape(const at::Tensor& param, const at::Tensor& loaded, const char* where) {
  if (param.sizes() != loaded.sizes())
    throw std::runtime_error(std::string(where) + ": param_data.shape=" + shape_string(param) +
                             " != loaded_weight.shape=" + shape_string(loaded));
}

at::Tensor scalar_to_one(const at::Tensor& loaded_weight) {
  return loaded_weight.dim() == 0 ? loaded_weight.reshape({1}) : loaded_weight;
}

// One scale per logical matrix.
std::pair<at::Tensor, at::Tensor> adjust_scalar_to_fused_array(const at::Tensor& param,
                                                               at::Tensor loaded_weight,
                                                               const LoadedShardId& shard_id) {
  std::int64_t index = 0;
  if (const auto* number = std::get_if<std::int64_t>(&shard_id)) {
    index = *number;
  } else if (const auto* name = std::get_if<std::string>(&shard_id)) {
    static const std::array<std::string_view, 3> kQkv{"q", "k", "v"};
    const auto found = std::find(kQkv.begin(), kQkv.end(), *name);
    if (found == kQkv.end()) throw std::invalid_argument("Unknown Shard Id " + *name);
    index = found - kQkv.begin();
  } else {
    throw std::invalid_argument("Unknown Shard Id");
  }
  if (loaded_weight.dim() != 0) {
    if (loaded_weight.size(0) != 1)
      throw std::runtime_error("adjust_scalar_to_fused_array: scale is not [1, ...]");
    loaded_weight = loaded_weight[0];
  }
  return {param[index], loaded_weight};
}

bool is_none(const LoadedShardId& shard_id) {
  return std::holds_alternative<std::monostate>(shard_id);
}

const std::string& qkv_shard(const LoadedShardId& shard_id) {
  const auto* name = std::get_if<std::string>(&shard_id);
  if (!name || (*name != "q" && *name != "k" && *name != "v"))
    throw std::invalid_argument("QKVParallelLinear: loaded_shard_id must be q, k or v");
  return *name;
}

void reject_shard_id(const LoadedShardId& shard_id, const char* layer) {
  if (!is_none(shard_id))
    throw std::invalid_argument(std::string(layer) + ".weight_loader takes no shard id");
}

bool weight_block_size(const LinearBase& layer, std::array<std::int64_t, 2>& block) {
  const auto* config = layer.quant_method().quant_config();
  const auto size = config ? config->weight_block_size() : std::nullopt;
  if (!size) return false;
  block = *size;
  return true;
}

std::int64_t block_n_of(const LinearBase& layer, const BasevLLMParameter& param) {
  std::array<std::int64_t, 2> block{};
  if (!weight_block_size(layer, block))
    throw std::logic_error(layer.prefix() +
                           ": BlockQuantScaleParameter without a weight_block_size");
  return param.format_ue8m0 ? 1 : block[0];
}

}  // namespace

// --- LinearMethodBase / UnquantizedLinearMethod -----------------------------

bool LinearMethodBase::uses_weight_loader_v2() const {
  // Methods whose parameters load through weight_loader_v2.
  static constexpr std::array<std::string_view, 20> kSupported{
      "CompressedTensorsLinearMethod", "AWQLinearMethod",
      "GPTQMarlinLinearMethod",        "Fp8LinearMethod",
      "BlockInt8LinearMethod",         "QQQLinearMethod",
      "GPTQMarlin24LinearMethod",      "TPUInt8LinearMethod",
      "GPTQLinearMethod",              "GPTQLinearAscendMethod",
      "GPTQLinearIntelAMXMethod",      "GPTQMoEAscendMethod",
      "GPTQMoEIntelAMXMethod",         "ModelOptFp8LinearMethod",
      "ModelOptFp4LinearMethod",       "IPEXAWQLinearMethod",
      "PetitNvFp4LinearMethod",        "QuarkInt4Fp8LinearMethod",
      "HummingLinearMethod",           "QuarkLinearMethod",
  };
  return std::find(kSupported.begin(), kSupported.end(), name()) != kSupported.end();
}

namespace {
void create_unquantized_weights(
    LinearBase& layer, std::int64_t input_size_per_partition,
    const std::vector<std::int64_t>& output_partition_sizes, std::int64_t, std::int64_t,
    at::ScalarType params_dtype) {
  const auto rows = std::accumulate(output_partition_sizes.begin(),
                                    output_partition_sizes.end(), std::int64_t{0});
  auto weight = std::make_unique<Parameter>(
      at::empty({rows, input_size_per_partition},
                at::TensorOptions().device(layer.device()).dtype(params_dtype)));
  weight->input_dim = 1;
  weight->output_dim = 0;
  weight->weight_loader = layer.method_weight_loader();
  layer.register_parameter("weight", std::move(weight));
}
}  // namespace

void UnquantizedLinearMethod::create_weights(
    LinearBase& layer, std::int64_t input_size_per_partition,
    const std::vector<std::int64_t>& output_partition_sizes, std::int64_t input_size,
    std::int64_t output_size, at::ScalarType params_dtype) {
  create_unquantized_weights(layer, input_size_per_partition, output_partition_sizes,
                            input_size, output_size, params_dtype);
  bf16_gemm_ = Bf16GemmDispatcher::create(layer.kernels(), layer.device(), params_dtype);
  if (!bf16_gemm_)
    package_gemm_ = PackageBf16Gemm::create(layer.kernels(), layer.tuning(), layer.device(),
                                            params_dtype);
}

at::Tensor UnquantizedLinearMethod::apply(const LinearBase& layer, const at::Tensor& x,
                                          const std::optional<at::Tensor>& bias) const {
  if (bf16_gemm_) return bf16_gemm_->apply(x, layer.param("weight").data, bias);
  if (auto out = apply_package_gemm(layer, x, bias)) return *std::move(out);
  return batch_invariant::linear(x, layer.param("weight").data, layer.kernels(), bias);
}

std::optional<at::Tensor> UnquantizedLinearMethod::apply_package_gemm(
    const LinearBase& layer, const at::Tensor& x, const std::optional<at::Tensor>& bias) const {
  if (!package_gemm_) return std::nullopt;
  return package_gemm_->apply(x, layer.param("weight").data, bias);
}

void UnquantizedEmbeddingMethod::create_weights(
    LinearBase& layer, std::int64_t input_size_per_partition,
    const std::vector<std::int64_t>& output_partition_sizes, std::int64_t input_size,
    std::int64_t output_size, at::ScalarType params_dtype) {
  create_unquantized_weights(layer, input_size_per_partition, output_partition_sizes,
                            input_size, output_size, params_dtype);
}

at::Tensor UnquantizedEmbeddingMethod::apply(const LinearBase& layer, const at::Tensor& x,
                                             const std::optional<at::Tensor>& bias) const {
  return batch_invariant::linear(x, layer.param("weight").data, layer.kernels(), bias);
}

at::Tensor UnquantizedEmbeddingMethod::embedding(const LinearBase& layer,
                                                 const at::Tensor& input) const {
  return at::embedding(layer.param("weight").data, input);
}

// --- LinearBase -------------------------------------------------------------

LinearBase::LinearBase(std::int64_t input_size, std::int64_t output_size, bool skip_bias_add,
                       at::ScalarType params_dtype, const QuantizationConfig* quant_config,
                       std::string prefix, at::Device device, LinearParallelGroup tp_group,
                       const PackageKernels* kernels, const AutotuneTable* tuning,
                       LayerKind kind)
    : input_size_(input_size),
      output_size_(output_size),
      skip_bias_add_(skip_bias_add),
      params_dtype_(params_dtype),
      quant_config_(quant_config),
      prefix_(std::move(prefix)),
      device_(device),
      tp_group_(tp_group),
      kind_(kind),
      kernels_(kernels),
      tuning_(tuning) {
  if (tp_group_.world_size <= 0 || tp_group_.rank_in_group < 0 ||
      tp_group_.rank_in_group >= tp_group_.world_size)
    throw std::invalid_argument(prefix_ + ": invalid linear parallel group");
  if (tp_group_.communicator &&
      (tp_group_.communicator->rank() != tp_group_.rank_in_group ||
       tp_group_.communicator->world_size() != tp_group_.world_size))
    throw std::invalid_argument(prefix_ + ": linear partition does not match its collective group");
  if (quant_config_) quant_method_ = quant_config_->get_quant_method(*this, prefix_);
  // A vocabulary layer whose config gives it no method is unquantized
  // (VocabParallelEmbedding: UnquantizedEmbeddingMethod).
  if (!quant_method_ && kind_ != LayerKind::Linear)
    quant_method_ = std::make_unique<UnquantizedEmbeddingMethod>();
  if (!quant_method_ && quant_config_)
    throw std::invalid_argument("quantization method " + quant_config_->get_name() +
                                " has no linear method for " + prefix_);
  if (!quant_method_) quant_method_ = std::make_unique<UnquantizedLinearMethod>();
}

void LinearBase::register_parameter(const std::string& name,
                                    std::unique_ptr<Parameter> parameter) {
  parameters_[name] = std::move(parameter);
}

Parameter* LinearBase::parameter(std::string_view name) const {
  const auto found = parameters_.find(name);
  return found == parameters_.end() ? nullptr : found->second.get();
}

Parameter& LinearBase::param(std::string_view name) const {
  auto* found = parameter(name);
  if (!found) throw std::out_of_range(prefix_ + " has no parameter " + std::string(name));
  return *found;
}

std::vector<std::string> LinearBase::parameter_names() const {
  std::vector<std::string> names;
  for (const auto& [name, parameter] : parameters_)
    if (parameter) names.push_back(name);
  return names;
}

const std::optional<at::Tensor> LinearBase::bias() const {
  const auto* found = parameter("bias");
  return found ? std::optional<at::Tensor>(found->data) : std::nullopt;
}

WeightLoader LinearBase::bound_weight_loader() {
  return [this](Parameter& param, const at::Tensor& loaded, const LoadedShardId& shard_id) {
    weight_loader(param, loaded, shard_id);
  };
}

WeightLoader LinearBase::method_weight_loader() {
  if (!quant_method_->uses_weight_loader_v2()) return bound_weight_loader();
  return [this](Parameter& param, const at::Tensor& loaded, const LoadedShardId& shard_id) {
    auto* parameter = dynamic_cast<BasevLLMParameter*>(&param);
    if (!parameter)
      throw std::logic_error(prefix_ + ": weight_loader_v2 needs a BasevLLMParameter");
    weight_loader_v2(*parameter, loaded, shard_id);
  };
}

void LinearBase::weight_loader_v2(BasevLLMParameter&, const at::Tensor&,
                                  const LoadedShardId&) {
  throw std::logic_error(prefix_ + ": this linear layer has no weight_loader_v2");
}

void LinearBase::create_bias(std::int64_t rows, bool zeros) {
  const auto options = param_options(params_dtype_);
  auto bias = std::make_unique<Parameter>(zeros ? at::zeros({rows}, options)
                                                : at::empty({rows}, options));
  bias->output_dim = 0;
  bias->weight_loader = bound_weight_loader();
  register_parameter("bias", std::move(bias));
}

at::Tensor LinearBase::forward(const at::Tensor& x) const {
  return quant_method_->apply(*this, x, skip_bias_add_ ? std::nullopt : bias());
}

// --- ReplicatedLinear -------------------------------------------------------

ReplicatedLinear::ReplicatedLinear(std::int64_t input_size, std::int64_t output_size,
                                   LinearOptions options)
    : LinearBase(input_size, output_size, options.skip_bias_add, options.params_dtype,
                 options.quant_config, options.prefix, options.device, {}, options.kernels,
                 options.tuning) {
  quant_method_->create_weights(*this, input_size_, {output_size_}, input_size_, output_size_,
                                params_dtype_);
  if (options.bias) create_bias(output_size_, false);
  else register_parameter("bias", nullptr);
}

void ReplicatedLinear::weight_loader(Parameter& param, const at::Tensor& loaded_weight,
                                     const LoadedShardId& loaded_shard_id) {
  reject_shard_id(loaded_shard_id, "ReplicatedLinear");
  const auto loaded = scalar_to_one(loaded_weight);
  assert_same_shape(param.data, loaded, "ReplicatedLinear.weight_loader");
  param.data.copy_(loaded);
}

// --- ColumnParallelLinear ---------------------------------------------------

ColumnParallelLinear::ColumnParallelLinear(std::int64_t input_size, std::int64_t output_size,
                                           LinearOptions options, bool gather_output)
    : ColumnParallelLinear(Uninitialized{}, options, input_size, output_size) {
  initialize_partition(options.bias, gather_output);
}

ColumnParallelLinear::ColumnParallelLinear(Uninitialized, LinearOptions options,
                                           std::int64_t input_size, std::int64_t output_size)
    : LinearBase(input_size, output_size, options.skip_bias_add, options.params_dtype,
                 options.quant_config, options.prefix, options.device, options.tp_group,
                 options.kernels, options.tuning) {
  use_presharded_weights_ = options.use_presharded_weights;
}

void ColumnParallelLinear::initialize_partition(bool bias, bool gather_output) {
  const auto tp_size = tp_group_.world_size;
  gather_output_ = gather_output;
  output_size_per_partition = divide(output_size_, tp_size);
  output_partition_sizes_ = {output_size_per_partition};
  if (!output_sizes_.empty()) {
    output_partition_sizes_.clear();
    for (const auto size : output_sizes_) output_partition_sizes_.push_back(divide(size, tp_size));
  }
  quant_method_->create_weights(*this, input_size_, output_partition_sizes_, input_size_,
                                output_size_, params_dtype_);
  if (bias) create_bias(output_size_per_partition, true);
  else register_parameter("bias", nullptr);
}

at::Tensor ColumnParallelLinear::forward(const at::Tensor& x) const {
  auto output = LinearBase::forward(x);
  return gather_output_ && tp_group_.world_size > 1
      ? collective_group(tp_group_)->all_gather(output) : output;
}

void ColumnParallelLinear::weight_loader(Parameter& param, const at::Tensor& loaded_weight,
                                         const LoadedShardId& loaded_shard_id) {
  reject_shard_id(loaded_shard_id, "ColumnParallelLinear");
  auto loaded = loaded_weight;
  if (param.output_dim) {
    const auto dim = *param.output_dim;
    const auto shard_size = param.data.size(dim);
    if (!use_presharded_weights_)
      loaded = loaded.narrow(dim, tp_group_.rank_in_group * shard_size, shard_size);
  }
  loaded = scalar_to_one(loaded);
  assert_same_shape(param.data, loaded, "ColumnParallelLinear.weight_loader");
  param.data.copy_(loaded);
}

void ColumnParallelLinear::weight_loader_v2(BasevLLMParameter& param,
                                            const at::Tensor& loaded_weight,
                                            const LoadedShardId& loaded_shard_id) {
  reject_shard_id(loaded_shard_id, "ColumnParallelLinear");
  if (loaded_weight.dim() == 0 && loaded_weight.numel() != 1)
    throw std::runtime_error(prefix_ + ": empty 0-dim weight");
  param.load_column_parallel_weight(scalar_to_one(loaded_weight), tp_group_.rank_in_group,
                                    use_presharded_weights_);
}

// --- MergedColumnParallelLinear ---------------------------------------------

MergedColumnParallelLinear::MergedColumnParallelLinear(std::int64_t input_size,
                                                       std::vector<std::int64_t> output_sizes,
                                                       LinearOptions options, bool gather_output)
    : ColumnParallelLinear(Uninitialized{}, options, input_size,
                           std::accumulate(output_sizes.begin(), output_sizes.end(),
                                           std::int64_t{0})) {
  output_sizes_ = std::move(output_sizes);
  for (const auto size : output_sizes_) divide(size, tp_group_.world_size);
  initialize_partition(options.bias, gather_output);
}

void MergedColumnParallelLinear::weight_loader(Parameter& param,
                                               const at::Tensor& loaded_weight,
                                               const LoadedShardId& loaded_shard_id) {
  if (std::holds_alternative<std::vector<std::int64_t>>(loaded_shard_id)) {
    if (auto* parameter = dynamic_cast<BasevLLMParameter*>(&param))
      return weight_loader_v2(*parameter, loaded_weight, loaded_shard_id);
    throw std::invalid_argument(
        "Shard id with multiple indices is not supported in weight_loader, please use "
        "weight_loader_v2 instead.");
  }
  const auto tp_rank = tp_group_.rank_in_group;
  const auto tp_size = tp_group_.world_size;
  auto param_data = param.data;
  auto loaded = loaded_weight;
  if (is_none(loaded_shard_id)) {
    if (!param.output_dim) {
      if (param.needs_scalar_to_array)
        std::tie(param_data, loaded) = adjust_scalar_to_fused_array(param_data, loaded, 0);
      assert_same_shape(param_data, loaded, "MergedColumnParallelLinear.weight_loader");
      param_data.copy_(loaded);
      return;
    }
    std::int64_t offset = 0;
    for (std::size_t i = 0; i < output_sizes_.size(); ++i) {
      const auto size = use_presharded_weights_ ? output_sizes_[i] / tp_size : output_sizes_[i];
      weight_loader(param, loaded.narrow(*param.output_dim, offset, size),
                    static_cast<std::int64_t>(i));
      offset += size;
    }
    return;
  }
  const auto shard = std::get<std::int64_t>(loaded_shard_id);
  if (shard < 0 || shard >= static_cast<std::int64_t>(output_sizes_.size()))
    throw std::out_of_range(prefix_ + ": merged shard id out of range");
  if (param.output_dim) {
    const auto dim = *param.output_dim;
    const auto shard_offset =
        std::accumulate(output_sizes_.begin(), output_sizes_.begin() + shard, std::int64_t{0}) /
        tp_size;
    const auto shard_size = output_sizes_[shard] / tp_size;
    param_data = param_data.narrow(dim, shard_offset, shard_size);
    const auto start_idx = tp_rank * shard_size;
    if (!use_presharded_weights_) {
      if (start_idx + shard_size > loaded.size(dim))
        loaded = pad_or_narrow_weight(loaded, dim, start_idx, shard_size);
      else
        loaded = loaded.narrow(dim, start_idx, shard_size);
    }
  } else if (param.is_metadata) {
    const auto shard_size = loaded.size(0);
    param_data = param_data.narrow(0, shard * shard_size, shard_size);
  } else if (param.needs_scalar_to_array) {
    std::tie(param_data, loaded) = adjust_scalar_to_fused_array(param_data, loaded, shard);
  }
  // Otherwise the weight is assumed to be the same for all partitions.
  assert_same_shape(param_data, loaded, "MergedColumnParallelLinear.weight_loader");
  param_data.copy_(loaded);
}

void MergedColumnParallelLinear::weight_loader_v2(BasevLLMParameter& param,
                                                  const at::Tensor& loaded_weight,
                                                  const LoadedShardId& loaded_shard_id) {
  const auto tp_rank = tp_group_.rank_in_group;
  const auto tp_size = tp_group_.world_size;
  const auto* tuple = std::get_if<std::vector<std::int64_t>>(&loaded_shard_id);
  if (is_none(loaded_shard_id) || tuple) {
    if (dynamic_cast<PerTensorScaleParameter*>(&param)) {
      if (loaded_weight.numel() != 1)
        throw std::invalid_argument(
            "Expected scalar scale for fused-in-checkpoint merged-column checkpoint load, "
            "got shape " + shape_string(loaded_weight));
      std::vector<std::int64_t> shard_ids;
      if (tuple) shard_ids = *tuple;
      else
        for (std::int64_t i = 0; i < param.data.size(0); ++i) shard_ids.push_back(i);
      for (const auto shard_id : shard_ids) {
        ShardLoad shard;
        shard.shard_id = shard_id;
        shard.tp_rank = tp_rank;
        param.load_merged_column_weight(loaded_weight, shard);
      }
      return;
    }
    if (dynamic_cast<BlockQuantScaleParameter*>(&param)) {
      load_merged_block_scale(param, loaded_weight);
      return;
    }
    // type(param) in (RowvLLMParameter, BasevLLMParameter).
    if (!param.is_column()) {
      ShardLoad shard;
      shard.tp_rank = tp_rank;
      param.load_merged_column_weight(loaded_weight, shard);
      return;
    }
    std::vector<std::int64_t> sizes;
    if (tuple && !tuple->empty())
      for (const auto index : *tuple) sizes.push_back(output_sizes_.at(index));
    load_fused_module_from_checkpoint(param, loaded_weight, sizes);
    return;
  }
  const auto shard_id = std::get<std::int64_t>(loaded_shard_id);
  if (shard_id < 0 || shard_id >= static_cast<std::int64_t>(output_sizes_.size()))
    throw std::out_of_range(prefix_ + ": merged shard id out of range");
  const auto before =
      std::accumulate(output_sizes_.begin(), output_sizes_.begin() + shard_id, std::int64_t{0});
  ShardLoad shard;
  shard.shard_id = shard_id;
  shard.tp_rank = tp_rank;
  shard.use_presharded_weights = use_presharded_weights_;
  if (dynamic_cast<BlockQuantScaleParameter*>(&param)) {
    const auto block_n = block_n_of(*this, param);
    shard.shard_offset = ((before + block_n - 1) / block_n) / tp_size;
    shard.shard_size = (output_sizes_[shard_id] + block_n - 1) / block_n / tp_size;
  } else {
    shard.shard_offset = before / tp_size;
    shard.shard_size = output_sizes_[shard_id] / tp_size;
  }
  param.load_merged_column_weight(loaded_weight, shard);
}

void MergedColumnParallelLinear::load_fused_module_from_checkpoint(
    BasevLLMParameter& param, const at::Tensor& loaded_weight,
    const std::vector<std::int64_t>& output_sizes) {
  const auto& sizes = output_sizes.empty() ? output_sizes_ : output_sizes;
  std::int64_t offset = 0;
  // Shards are numbered by their position in `sizes`.
  for (std::size_t i = 0; i < sizes.size(); ++i) {
    weight_loader_v2(param, loaded_weight.narrow(*param.output_dim, offset, sizes[i]),
                     static_cast<std::int64_t>(i));
    offset += sizes[i];
  }
}

void MergedColumnParallelLinear::load_merged_block_scale(BasevLLMParameter& param,
                                                         const at::Tensor& loaded_weight) {
  const auto block_n = block_n_of(*this, param);
  const auto tp_size = tp_group_.world_size;
  std::int64_t offset = 0;
  for (std::size_t i = 0; i < output_sizes_.size(); ++i) {
    const auto blocks = (output_sizes_[i] + block_n - 1) / block_n;
    ShardLoad shard;
    shard.shard_id = static_cast<std::int64_t>(i);
    shard.shard_offset = offset / tp_size;
    shard.shard_size = blocks / tp_size;
    shard.tp_rank = tp_group_.rank_in_group;
    shard.use_presharded_weights = use_presharded_weights_;
    param.load_merged_column_weight(loaded_weight.narrow(*param.output_dim, offset, blocks),
                                    shard);
    offset += blocks;
  }
}

// --- QKVParallelLinear ------------------------------------------------------

QKVParallelLinear::QKVParallelLinear(std::int64_t hidden_size, std::int64_t head_size,
                                     std::int64_t total_num_heads,
                                     std::optional<std::int64_t> total_num_kv_heads,
                                     LinearOptions options,
                                     std::optional<std::int64_t> v_head_size,
                                     std::optional<LinearParallelGroup> kv_tp_group)
    : QKVParallelLinear(
          hidden_size, head_size, total_num_heads, total_num_kv_heads.value_or(total_num_heads),
          options,
          [&] {
            const auto kv_heads = total_num_kv_heads.value_or(total_num_heads);
            const auto tp_size = options.tp_group.world_size;
            const auto kv_tp_size = kv_tp_group.value_or(options.tp_group).world_size;
            Sizes sizes{};
            sizes.num_heads = divide(total_num_heads, tp_size);
            if (kv_tp_size >= kv_heads) {
              sizes.num_kv_heads = 1;
              sizes.num_kv_head_replicas = divide(kv_tp_size, kv_heads);
            } else {
              sizes.num_kv_heads = divide(kv_heads, kv_tp_size);
              sizes.num_kv_head_replicas = 1;
            }
            sizes.v_head_size = v_head_size.value_or(head_size);
            sizes.output_size = (sizes.num_heads * head_size + sizes.num_kv_heads * head_size +
                                 sizes.num_kv_heads * sizes.v_head_size) *
                                tp_size;
            return sizes;
          }(),
          kv_tp_group.value_or(options.tp_group)) {}

QKVParallelLinear::QKVParallelLinear(std::int64_t hidden_size, std::int64_t head_size,
                                     std::int64_t total_num_heads,
                                     std::int64_t total_num_kv_heads, LinearOptions options,
                                     Sizes sizes, LinearParallelGroup kv_tp_group)
    : ColumnParallelLinear(Uninitialized{}, options, hidden_size, sizes.output_size),
      hidden_size_(hidden_size),
      head_size_(head_size),
      v_head_size_(sizes.v_head_size),
      total_num_heads_(total_num_heads),
      total_num_kv_heads_(total_num_kv_heads),
      num_heads_(sizes.num_heads),
      num_kv_heads_(sizes.num_kv_heads),
      num_kv_head_replicas_(sizes.num_kv_head_replicas),
      kv_tp_group_(kv_tp_group) {
  const auto tp_size = tp_group_.world_size;
  output_sizes_ = {num_heads_ * head_size_ * tp_size, num_kv_heads_ * head_size_ * tp_size,
                   num_kv_heads_ * v_head_size_ * tp_size};
  initialize_partition(options.bias, false);
}

std::int64_t QKVParallelLinear::shard_offset(std::string_view shard_id) const {
  if (shard_id == "q") return 0;
  if (shard_id == "k") return num_heads_ * head_size_;
  if (shard_id == "v") return (num_heads_ + num_kv_heads_) * head_size_;
  return (num_heads_ + num_kv_heads_) * head_size_ + num_kv_heads_ * v_head_size_;  // total
}

std::int64_t QKVParallelLinear::shard_size(std::string_view shard_id) const {
  if (shard_id == "q") return num_heads_ * head_size_;
  if (shard_id == "k") return num_kv_heads_ * head_size_;
  return num_kv_heads_ * v_head_size_;
}

void QKVParallelLinear::load_fused_module_from_checkpoint(BasevLLMParameter& param,
                                                          const at::Tensor& loaded_weight) {
  const std::array<std::tuple<const char*, std::int64_t, std::int64_t>, 3> offsets{{
      {"q", 0, total_num_heads_ * head_size_},
      {"k", total_num_heads_ * head_size_, total_num_kv_heads_ * head_size_},
      {"v", (total_num_heads_ + total_num_kv_heads_) * head_size_,
       total_num_kv_heads_ * v_head_size_},
  }};
  for (const auto& [shard_id, offset, size] : offsets) {
    // Narrow only when the weights are not presharded.
    const auto shard = use_presharded_weights_
                           ? loaded_weight
                           : loaded_weight.narrow(*param.output_dim, offset, size);
    weight_loader_v2(param, shard, std::string(shard_id));
  }
}

void QKVParallelLinear::load_qkv_block_scale(BasevLLMParameter& param,
                                             const at::Tensor& loaded_weight) {
  std::array<std::int64_t, 2> block{};
  if (!weight_block_size(*this, block))
    throw std::logic_error(prefix_ + ": BlockQuantScaleParameter without a weight_block_size");
  const auto block_n = block[0];
  const auto q_size = total_num_heads_ * head_size_ / block_n;
  const auto k_size = total_num_kv_heads_ * head_size_ / block_n;
  const auto v_size = total_num_kv_heads_ * v_head_size_ / block_n;
  const std::array<std::tuple<const char*, std::int64_t, std::int64_t>, 3> offsets{{
      {"q", 0, q_size}, {"k", q_size, k_size}, {"v", q_size + k_size, v_size}}};
  for (const auto& [shard_id, offset, size] : offsets) {
    ShardLoad shard;
    shard.shard_id = std::string(shard_id);
    shard.num_heads = num_kv_head_replicas_;
    shard.shard_offset = shard_offset(shard_id) / block_n;
    shard.shard_size = shard_size(shard_id) / block_n;
    shard.tp_rank = std::string_view(shard_id) == "q" ? tp_group_.rank_in_group
                                                      : kv_tp_group_.rank_in_group;
    shard.use_presharded_weights = use_presharded_weights_;
    param.load_qkv_weight(loaded_weight.narrow(*param.output_dim, offset, size), shard);
  }
}

void QKVParallelLinear::weight_loader_v2(BasevLLMParameter& param,
                                         const at::Tensor& loaded_weight,
                                         const LoadedShardId& loaded_shard_id) {
  if (is_none(loaded_shard_id)) {
    if (dynamic_cast<PerTensorScaleParameter*>(&param)) {
      if (loaded_weight.numel() != 1)
        throw std::invalid_argument(
            "Expected scalar scale for fused-in-checkpoint QKV checkpoint load when "
            "loaded_shard_id is None, got shape " + shape_string(loaded_weight));
      for (const char* shard_id : {"q", "k", "v"}) {
        ShardLoad shard;
        shard.shard_id = std::string(shard_id);
        param.load_qkv_weight(loaded_weight, shard);
      }
      return;
    }
    if (!param.is_column()) {
      param.load_qkv_weight(loaded_weight, ShardLoad{});
      return;
    }
    if (dynamic_cast<BlockQuantScaleParameter*>(&param)) {
      load_qkv_block_scale(param, loaded_weight);
      return;
    }
    load_fused_module_from_checkpoint(param, loaded_weight);
    return;
  }
  const auto& shard_id = qkv_shard(loaded_shard_id);
  ShardLoad shard;
  shard.shard_id = shard_id;
  shard.shard_offset = shard_offset(shard_id);
  shard.shard_size = shard_size(shard_id);
  if (dynamic_cast<BlockQuantScaleParameter*>(&param)) {
    const auto block_n = block_n_of(*this, param);
    shard.shard_offset = (*shard.shard_offset + block_n - 1) / block_n;
    shard.shard_size = (*shard.shard_size + block_n - 1) / block_n;
  }
  shard.num_heads = num_kv_head_replicas_;
  shard.tp_rank = shard_id == "q" ? tp_group_.rank_in_group : kv_tp_group_.rank_in_group;
  shard.use_presharded_weights = use_presharded_weights_;
  param.load_qkv_weight(loaded_weight, shard);
}

void QKVParallelLinear::weight_loader(Parameter& param, const at::Tensor& loaded_weight,
                                      const LoadedShardId& loaded_shard_id) {
  auto param_data = param.data;
  auto loaded = loaded_weight;
  if (is_none(loaded_shard_id)) {
    if (!param.output_dim) {
      if (param.needs_scalar_to_array)
        std::tie(param_data, loaded) = adjust_scalar_to_fused_array(param_data, loaded, 0);
      assert_same_shape(param_data, loaded, "QKVParallelLinear.weight_loader");
      param_data.copy_(loaded);
      return;
    }
    const std::array<std::tuple<const char*, std::int64_t, std::int64_t>, 3> offsets{{
        {"q", 0, total_num_heads_ * head_size_},
        {"k", total_num_heads_ * head_size_, total_num_kv_heads_ * head_size_},
        {"v", (total_num_heads_ + total_num_kv_heads_) * head_size_,
         total_num_kv_heads_ * v_head_size_},
    }};
    for (const auto& [shard_id, offset, size] : offsets) {
      const auto shard = use_presharded_weights_
                             ? loaded
                             : loaded.narrow(*param.output_dim, offset, size);
      weight_loader(param, shard, std::string(shard_id));
    }
    return;
  }
  const auto& shard_id = qkv_shard(loaded_shard_id);
  if (param.output_dim) {
    const auto dim = *param.output_dim;
    const auto size = shard_size(shard_id);
    param_data = param_data.narrow(dim, shard_offset(shard_id), size);
    const auto rank = shard_id == "q" ? tp_group_.rank_in_group
                                      : kv_tp_group_.rank_in_group / num_kv_head_replicas_;
    if (!use_presharded_weights_) loaded = loaded.narrow(dim, rank * size, size);
  } else if (param.is_metadata) {
    const auto size = loaded.size(0);
    const std::int64_t index = shard_id == "q" ? 0 : shard_id == "k" ? 1 : 2;
    param_data = param_data.narrow(0, index * size, size);
  } else if (param.needs_scalar_to_array) {
    std::tie(param_data, loaded) = adjust_scalar_to_fused_array(param_data, loaded, shard_id);
  }
  assert_same_shape(param_data, loaded, "QKVParallelLinear.weight_loader");
  param_data.copy_(loaded);
}

// --- RowParallelLinear ------------------------------------------------------

RowParallelLinear::RowParallelLinear(std::int64_t input_size, std::int64_t output_size,
                                     LinearOptions options, bool input_is_parallel,
                                     bool reduce_results)
    : LinearBase(input_size, output_size, options.skip_bias_add, options.params_dtype,
                 options.quant_config, options.prefix, options.device, options.tp_group,
                 options.kernels, options.tuning),
      input_is_parallel_(input_is_parallel), reduce_results_(reduce_results) {
  use_presharded_weights_ = options.use_presharded_weights;
  input_size_per_partition = divide(input_size_, tp_group_.world_size);
  quant_method_->create_weights(*this, input_size_per_partition, {output_size_}, input_size_,
                                output_size_, params_dtype_);
  if (options.bias) create_bias(output_size_, true);
  else register_parameter("bias", nullptr);
}

void RowParallelLinear::weight_loader(Parameter& param, const at::Tensor& loaded_weight,
                                      const LoadedShardId& loaded_shard_id) {
  reject_shard_id(loaded_shard_id, "RowParallelLinear");
  auto loaded = loaded_weight;
  if (param.input_dim && !use_presharded_weights_) {
    const auto dim = *param.input_dim;
    const auto shard_size = param.data.size(dim);
    const auto start_idx = tp_group_.rank_in_group * shard_size;
    if (start_idx + shard_size > loaded.size(dim))
      loaded = pad_or_narrow_weight(loaded, dim, start_idx, shard_size);
    else
      loaded = loaded.narrow(dim, start_idx, shard_size);
  }
  loaded = scalar_to_one(loaded);
  assert_same_shape(param.data, loaded, "RowParallelLinear.weight_loader");
  param.data.copy_(loaded);
}

void RowParallelLinear::weight_loader_v2(BasevLLMParameter& param,
                                         const at::Tensor& loaded_weight,
                                         const LoadedShardId& loaded_shard_id) {
  reject_shard_id(loaded_shard_id, "RowParallelLinear");
  param.load_row_parallel_weight(scalar_to_one(loaded_weight), tp_group_.rank_in_group,
                                 use_presharded_weights_);
}

at::Tensor RowParallelLinear::forward(const at::Tensor& x) const {
  return forward(x, false);
}

at::Tensor RowParallelLinear::forward(const at::Tensor& x, bool skip_all_reduce) const {
  const auto tp_rank = tp_group_.rank_in_group;
  const auto input = input_is_parallel_
                         ? x
                         : x.tensor_split(tp_group_.world_size, -1)[tp_rank].contiguous();
  // Only rank 0 adds the bias, so the reduced output has it once.
  const auto bias_ = tp_rank > 0 || skip_bias_add_ ? std::nullopt : bias();
  auto output = quant_method_->apply(*this, input, bias_);
  if (reduce_results_ && tp_group_.world_size > 1 && !skip_all_reduce) {
    std::vector<at::Tensor> tensors{output};
    collective_group(tp_group_)->all_reduce_sum(tensors);
    output = tensors.front();
  }
  return output;
}

// --- load_weights -----------------------------------------------------------

void load_weights(LinearBase& layer, TorchCheckpoint& checkpoint,
                  const std::vector<StackedParam>& mapping) {
  for (const auto& source : mapping) {
    if (!checkpoint.contains(source.checkpoint_module + ".weight"))
      throw std::runtime_error("checkpoint has no " + source.checkpoint_module + ".weight for " +
                               layer.prefix());
    for (const auto& name : layer.parameter_names()) {
      const auto tensor = source.checkpoint_module + "." + name;
      if (!checkpoint.contains(tensor)) continue;
      auto& param = layer.param(name);
      param.weight_loader(param, checkpoint.view(tensor), source.shard_id);
    }
  }
  layer.process_weights_after_loading();
}

MergedColumnParallelRepeatedLinear::MergedColumnParallelRepeatedLinear(
    std::int64_t input, std::vector<std::int64_t> column,
    std::vector<std::int64_t> repeated, LinearOptions options)
    : LinearBase(input,
          std::accumulate(column.begin(), column.end(), std::int64_t{0}) +
              std::accumulate(repeated.begin(), repeated.end(), std::int64_t{0}),
          options.skip_bias_add, options.params_dtype, options.quant_config,
          options.prefix, options.device, options.tp_group, options.kernels, options.tuning),
      num_column_parallel_(column.size()) {
  if (options.bias || options.quant_config || options.use_presharded_weights)
    throw std::invalid_argument("MergedColumnParallelRepeatedLinear supports unquantized, bias-free weights only");
  for (auto size : column) sizes_.push_back(divide(size, tp_group_.world_size));
  sizes_.insert(sizes_.end(), repeated.begin(), repeated.end());
  if (input <= 0 || sizes_.empty() || std::any_of(sizes_.begin(), sizes_.end(), [](auto n) { return n <= 0; }))
    throw std::invalid_argument("invalid repeated linear geometry");
  quant_method_->create_weights(*this, input, sizes_, input, output_size_, params_dtype_);
}
void MergedColumnParallelRepeatedLinear::weight_loader(
    Parameter& param, const at::Tensor& source, const LoadedShardId& shard) {
  const auto* id = std::get_if<std::int64_t>(&shard);
  if (!id || *id < 0 || static_cast<std::size_t>(*id) >= sizes_.size() || !param.output_dim)
    throw std::invalid_argument("repeated linear requires a valid integer shard id");
  const auto offset = std::accumulate(sizes_.begin(), sizes_.begin() + *id, std::int64_t{0});
  auto loaded = source;
  if (static_cast<std::size_t>(*id) < num_column_parallel_)
    loaded = loaded.narrow(*param.output_dim, tp_group_.rank_in_group * sizes_[*id], sizes_[*id]);
  auto target = param.data.narrow(*param.output_dim, offset, sizes_[*id]);
  assert_same_shape(target, loaded, "MergedColumnParallelRepeatedLinear");
  target.copy_(loaded);
}
ColumnParallelBatchedLinear::ColumnParallelBatchedLinear(
    std::int64_t batch, std::int64_t input, std::int64_t output,
    at::ScalarType dtype, LinearParallelGroup group, at::Device device)
    : group_(group), weight_(at::empty({batch, divide(output, group.world_size), input},
          at::TensorOptions().dtype(dtype).device(device))) {
  if (batch <= 0 || input <= 0 || output <= 0 || group.rank_in_group < 0 ||
      group.rank_in_group >= group.world_size)
    throw std::invalid_argument("invalid batched linear geometry/group");
  weight_.weight_loader = [this](Parameter& param, const at::Tensor& source, const LoadedShardId& shard) {
    const auto* id = std::get_if<std::int64_t>(&shard);
    if (!id || *id < 0 || *id >= param.data.size(0))
      throw std::invalid_argument("batched linear requires a valid integer shard id");
    const auto size = param.data.size(1);
    auto target = param.data.select(0, *id);
    auto loaded = source.narrow(0, group_.rank_in_group * size, size);
    assert_same_shape(target, loaded, "ColumnParallelBatchedLinear");
    target.copy_(loaded);
  };
}
at::Tensor ColumnParallelBatchedLinear::forward(const at::Tensor& input) const {
  return at::bmm(input, weight_.data.transpose(-1, -2));
}

}  // namespace qvac_grid
