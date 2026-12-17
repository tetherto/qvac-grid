#include "qvac_grid/models/deepseek_v4/deepseek_v4_weights.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_non_expert_weights.h"
#include "qvac_grid/layers/moe/fused_moe.h"

#include <ATen/Functions.h>

#include <algorithm>
#include <cstddef>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace qvac_grid {
namespace {

at::ScalarType scalar_type(std::string_view dtype) {
  if (dtype == "BF16") return at::kBFloat16;
  if (dtype == "F16") return at::kHalf;
  if (dtype == "F32") return at::kFloat;
  if (dtype == "F8_E4M3") return at::kFloat8_e4m3fn;
  if (dtype == "F8_E8M0") return at::kFloat8_e8m0fnu;
  if (dtype == "I8") return at::kChar;
  if (dtype == "U8") return at::kByte;
  if (dtype == "I32") return at::kInt;
  if (dtype == "I64") return at::kLong;
  throw std::runtime_error("unsupported DeepSeek parameter dtype: " +
                           std::string(dtype));
}

at::ScalarType destination_scalar_type(
    std::string_view parameter_name, std::string_view source_dtype) {
  // The HashTopK lookup table is int32; checkpoint storage is int64 and is
  // cast during parameter loading.
  if (parameter_name.ends_with(".topk.tid2eid")) return at::kInt;
  // Routed MXFP4 expert scales stay one-byte E8M0 for
  // Marlin. Dense MXFP8 layers materialize the DeepGEMM-facing scale as FP32
  // powers of two on Hopper. Copying from float8_e8m0 performs that exact
  // numerical conversion while streaming the checkpoint.
  if (source_dtype == "F8_E8M0" &&
      parameter_name.find(".experts.") == std::string_view::npos) {
    return at::kFloat;
  }
  return scalar_type(source_dtype);
}

std::optional<std::int64_t> layer_id(std::string_view checkpoint_name) {
  constexpr std::string_view prefix = "layers.";
  if (!checkpoint_name.starts_with(prefix)) return std::nullopt;
  const std::size_t end = checkpoint_name.find('.', prefix.size());
  if (end == std::string_view::npos) return std::nullopt;
  return std::stoll(std::string(
      checkpoint_name.substr(prefix.size(), end - prefix.size())));
}

bool include_slice(const DeepseekV4WeightSlice& slice,
                   std::int64_t layer_limit) {
  if (slice.component != DeepseekV4WeightComponent::Target) return false;
  const auto layer = layer_id(slice.checkpoint_name);
  return !layer || layer_limit == 0 || *layer < layer_limit;
}

bool include_dspark_slice(const DeepseekV4WeightSlice& slice) {
  return slice.component == DeepseekV4WeightComponent::DSpark;
}

std::string canonical_name(const DeepseekV4WeightSlice& slice) {
  std::string result = slice.parameter_name;
  if (!slice.expert_id) return result;
  const std::string marker =
      ".experts." + std::to_string(*slice.expert_id) + ".";
  const std::size_t position = result.find(marker);
  if (position == std::string::npos)
    throw std::runtime_error("expert parameter lost its expert id: " + result);
  result.replace(position, marker.size(), ".experts.");
  return result;
}

std::vector<std::int64_t> packed_shape(
    const DeepseekV4WeightSlice& slice,
    const DeepseekV4ModelConfig& config) {
  std::vector<std::int64_t> shape = slice.local_shape;
  switch (slice.packing) {
    case DeepseekV4PackingKind::None:
      break;
    case DeepseekV4PackingKind::GateUp:
    case DeepseekV4PackingKind::CompressorKvGate:
      shape.at(0) *= 2;
      break;
    case DeepseekV4PackingKind::ExpertGateUp:
      shape.at(0) *= 2;
      shape.insert(shape.begin(), config.n_routed_experts);
      break;
    case DeepseekV4PackingKind::ExpertDown:
      shape.insert(shape.begin(), config.n_routed_experts);
      break;
  }
  return shape;
}

// Register the model's allocated non-expert parameters with their TP loaders.
// All conversion still occurs in copy_ into the original destination dtype.
void register_non_expert_weights(
    ModelWeights& registry,
    const std::map<std::string, const DeepseekV4WeightSlice*, std::less<>>& prototype,
    std::unordered_map<std::string, at::Tensor>& tensors) {
  for (const auto& [name, slice] : prototype) {
    if (slice->expert_id) continue;
    registry.add(name, tensors.at(name), [part = *slice](
        Parameter& parameter, const at::Tensor& source, const LoadedShardId& shard) {
      at::Tensor local = source;
      if (part.tensor_parallel_dimension)
        local = local.narrow(*part.tensor_parallel_dimension, part.narrow_start, part.narrow_length);
      at::Tensor destination = parameter.data;
      if (part.packing == DeepseekV4PackingKind::GateUp) {
        const auto id = std::get<std::int64_t>(shard);
        if (id < 0 || id > 1) throw std::invalid_argument("invalid gate/up shard");
        destination = destination.narrow(0, id * part.local_shape.at(0), part.local_shape.at(0));
      }
      if (destination.sizes() != local.sizes())
        throw std::runtime_error("non-expert parameter shape mismatch: " + part.parameter_name);
      destination.copy_(local.contiguous());
    });
    if (slice->packing == DeepseekV4PackingKind::GateUp)
      registry.require_shards(name, {std::int64_t{0}, std::int64_t{1}});
  }
}

at::Tensor source_view(const DeepseekV4WeightSlice& slice, std::span<const std::byte> bytes) {
  return at::from_blob(const_cast<std::byte*>(bytes.data()), slice.source.shape,
      at::TensorOptions().device(at::kCPU).dtype(scalar_type(slice.source.dtype)));
}

std::string unpacked_name(const DeepseekV4WeightSlice& slice) {
  if (slice.component == DeepseekV4WeightComponent::Target)
    return DeepseekV4WeightSchema::remap_target_weight_name(slice.checkpoint_name);
  return *DeepseekV4WeightSchema::remap_dspark_weight_name(slice.checkpoint_name);
}

// On Hopper every attention absorb weight is expanded to BF16 once at load
// time and served by the ordinary BF16 batched einsum path (no FP8 wo_a
// GEMM).  The conversion is a release/checkpoint operation, never a decode
// kernel.
void dequantize_wo_a_weights(
    std::unordered_map<std::string, at::Tensor>& tensors) {
  std::vector<std::string> names;
  names.reserve(tensors.size());
  for (const auto& [name, _] : tensors) {
    if (name.ends_with(".self_attn.wo_a.weight")) names.push_back(name);
  }
  for (const std::string& name : names) {
    at::Tensor& weight = tensors.at(name);
    if (weight.scalar_type() == at::kBFloat16) continue;
    if (weight.scalar_type() != at::kFloat8_e4m3fn || weight.dim() != 2 ||
        weight.size(0) % 128 != 0 || weight.size(1) % 128 != 0) {
      throw std::runtime_error("invalid DeepSeek wo_a FP8 checkpoint ABI: " +
                               name);
    }
    const std::string scale_name =
        name.substr(0, name.size() - std::string("weight").size()) +
        "weight_scale_inv";
    const auto scale_position = tensors.find(scale_name);
    if (scale_position == tensors.end()) {
      throw std::runtime_error("missing DeepSeek wo_a scale: " + scale_name);
    }
    const at::Tensor& scale = scale_position->second;
    if (scale.dim() != 2 ||
        scale.sizes() != at::IntArrayRef(
            {weight.size(0) / 128, weight.size(1) / 128})) {
      throw std::runtime_error("invalid DeepSeek wo_a scale ABI: " +
                               scale_name);
    }
    const std::int64_t rows = weight.size(0);
    const std::int64_t columns = weight.size(1);
    weight = (weight.to(at::kFloat)
                  .view({rows / 128, 128, columns / 128, 128}) *
              scale.to(at::kFloat)
                  .view({rows / 128, 1, columns / 128, 1}))
                 .view({rows, columns})
                 .to(at::kBFloat16)
                 .contiguous();
    tensors.erase(scale_position);
  }
}

}  // namespace

DeepseekV4Weights::DeepseekV4Weights(
    std::filesystem::path model_directory, DeepseekV4ModelConfig config,
    std::int64_t tensor_parallel_rank, std::int64_t tensor_parallel_size,
    at::Device device, DeepseekV4AttentionParallel attention)
    : model_directory_(std::move(model_directory)),
      config_(std::move(config)),
      schema_(DeepseekV4WeightSchema::from_model_directory(model_directory_)),
      rank_(tensor_parallel_rank),
      world_size_(tensor_parallel_size),
      attention_(attention),
      device_(device),
      quant_config_(get_quant_config(model_directory_, {})) {
  config_.validate_tensor_parallel(world_size_);
  if (rank_ < 0 || rank_ >= world_size_)
    throw std::invalid_argument("DeepSeek TP rank is out of range");
  if (device_.is_cuda() && device_.index() < 0)
    throw std::invalid_argument("DeepSeek CUDA device index is required");
}

void DeepseekV4Weights::load_target(std::int64_t layer_limit) {
  if (!tensors_.empty())
    throw std::logic_error("DeepSeek target weights are already loaded");
  if (layer_limit < 0 || layer_limit > config_.num_hidden_layers)
    throw std::invalid_argument("DeepSeek layer limit is invalid");

  DeepseekV4WeightLoader loader(
      model_directory_, config_, schema_, rank_, world_size_, attention_);
  const DeepseekV4WeightLoadPlan plan = loader.plan();
  std::map<std::string, const DeepseekV4WeightSlice*, std::less<>> prototype;
  for (const auto& slice : plan.weights) {
    if (!include_slice(slice, layer_limit)) continue;
    const std::string name = canonical_name(slice);
    const auto [position, inserted] = prototype.emplace(name, &slice);
    if (!inserted) {
      const auto* first = position->second;
      if (first->source.dtype != slice.source.dtype ||
          packed_shape(*first, config_) != packed_shape(slice, config_) ||
          first->packing != slice.packing) {
        throw std::runtime_error(
            "incompatible slices target the same DeepSeek parameter: " + name);
      }
    }
  }
  for (const auto& [name, slice] : prototype) {
    tensors_.emplace(
        name,
        at::empty(packed_shape(*slice, config_),
                  at::TensorOptions().device(device_).dtype(
                      destination_scalar_type(name, slice->source.dtype))));
  }

  ModelWeights registry;
  register_non_expert_weights(registry, prototype, tensors_);
  registry.expert_params_mapping = FusedMoE::make_expert_params_mapping(
      "gate_proj", "down_proj", "up_proj", config_.n_routed_experts);
  for (const auto& [name, slice] : prototype) {
    if (!slice->expert_id) continue;
    auto parameter_name = name;
    const std::string projection = slice->packing == DeepseekV4PackingKind::ExpertDown
        ? "down_proj." : "gate_up_proj.";
    parameter_name.replace(parameter_name.find(projection), projection.size(),
                           slice->packing == DeepseekV4PackingKind::ExpertDown ? "w2_" : "w13_");
    FusedMoE::register_expert_parameter(registry, parameter_name, tensors_.at(name),
                                       0, rank_, world_size_);
  }
  std::set<std::string, std::less<>> consumed;
  deepseek_v4_load_non_expert_weights(registry, [&](auto&& visit) {
    loader.visit(plan, [&](const DeepseekV4WeightSlice& slice, std::span<const std::byte> bytes) {
      if (!include_slice(slice, layer_limit)) return;
      if (!consumed.insert(slice.checkpoint_name).second)
        throw std::runtime_error("duplicate checkpoint tensor: " + slice.checkpoint_name);
      visit(unpacked_name(slice), [&] { return source_view(slice, bytes); });
    });
  });
  const std::size_t expected = static_cast<std::size_t>(std::count_if(
      plan.weights.begin(), plan.weights.end(), [&](const auto& slice) {
        return include_slice(slice, layer_limit);
      }));
  if (consumed.size() != expected) {
    throw std::runtime_error("DeepSeek target loader left tensors unconsumed");
  }
  dequantize_wo_a_weights(tensors_);
}

void DeepseekV4Weights::load_dspark() {
  DeepseekV4WeightLoader loader(
      model_directory_, config_, schema_, rank_, world_size_, attention_);
  const DeepseekV4WeightLoadPlan plan = loader.plan();
  std::map<std::string, const DeepseekV4WeightSlice*, std::less<>> prototype;
  for (const auto& slice : plan.weights) {
    if (!include_dspark_slice(slice)) continue;
    const std::string name = canonical_name(slice);
    const auto [position, inserted] = prototype.emplace(name, &slice);
    if (!inserted) {
      const auto* first = position->second;
      if (first->source.dtype != slice.source.dtype ||
          packed_shape(*first, config_) != packed_shape(slice, config_) ||
          first->packing != slice.packing) {
        throw std::runtime_error(
            "incompatible slices target the same DSpark parameter: " + name);
      }
    }
    if (tensors_.contains(name)) {
      throw std::logic_error("DeepSeek DSpark weights are already loaded");
    }
  }
  for (const auto& [name, slice] : prototype) {
    tensors_.emplace(
        name,
        at::empty(packed_shape(*slice, config_),
                  at::TensorOptions().device(device_).dtype(
                      destination_scalar_type(name, slice->source.dtype))));
  }
  ModelWeights registry;
  register_non_expert_weights(registry, prototype, tensors_);
  registry.expert_params_mapping = FusedMoE::make_expert_params_mapping(
      "gate_proj", "down_proj", "up_proj", config_.n_routed_experts);
  for (const auto& [name, slice] : prototype) {
    if (!slice->expert_id) continue;
    auto parameter_name = name;
    const std::string projection = slice->packing == DeepseekV4PackingKind::ExpertDown
        ? "down_proj." : "gate_up_proj.";
    parameter_name.replace(parameter_name.find(projection), projection.size(),
                           slice->packing == DeepseekV4PackingKind::ExpertDown ? "w2_" : "w13_");
    FusedMoE::register_expert_parameter(registry, parameter_name, tensors_.at(name),
                                       0, rank_, world_size_);
  }
  std::set<std::string, std::less<>> consumed;
  deepseek_v4_load_non_expert_weights(registry, [&](auto&& visit) {
    loader.visit(plan, [&](const DeepseekV4WeightSlice& slice, std::span<const std::byte> bytes) {
      if (!include_dspark_slice(slice)) return;
      if (!consumed.insert(slice.checkpoint_name).second)
        throw std::runtime_error("duplicate checkpoint tensor: " + slice.checkpoint_name);
      visit(unpacked_name(slice), [&] { return source_view(slice, bytes); });
    });
  });
  if (consumed.size() != static_cast<std::size_t>(std::count_if(
          plan.weights.begin(), plan.weights.end(), include_dspark_slice))) {
    throw std::runtime_error("DeepSeek DSpark loader left tensors unconsumed");
  }
  dequantize_wo_a_weights(tensors_);
}

bool DeepseekV4Weights::contains(std::string_view name) const {
  return tensors_.find(std::string(name)) != tensors_.end();
}

const at::Tensor& DeepseekV4Weights::tensor(std::string_view name) const {
  const auto found = tensors_.find(std::string(name));
  if (found == tensors_.end())
    throw std::out_of_range("DeepSeek parameter is not loaded: " +
                            std::string(name));
  return found->second;
}

at::Tensor DeepseekV4Weights::take_tensor(std::string_view name) {
  const auto found = tensors_.find(std::string(name));
  if (found == tensors_.end())
    throw std::out_of_range("DeepSeek parameter is not loaded: " +
                            std::string(name));
  at::Tensor result = std::move(found->second);
  tensors_.erase(found);
  return result;
}

std::uint64_t DeepseekV4Weights::allocated_bytes() const noexcept {
  std::uint64_t result = 0;
  for (const auto& [_, tensor] : tensors_)
    result += static_cast<std::uint64_t>(tensor.numel()) * tensor.element_size();
  return result;
}

}  // namespace qvac_grid
