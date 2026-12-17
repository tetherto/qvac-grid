#include "qvac_grid/models/deepseek_v4/deepseek_v4_weight_loader.h"

#include <algorithm>
#include <limits>
#include <map>
#include <stdexcept>
#include <string_view>

namespace qvac_grid {
namespace {

at::ScalarType scalar_type(std::string_view dtype) {
  if (dtype == "BF16") return at::kBFloat16;
  if (dtype == "F16") return at::kHalf;
  if (dtype == "F32") return at::kFloat;
  if (dtype == "F64") return at::kDouble;
  if (dtype == "F8_E4M3") return at::kFloat8_e4m3fn;
  if (dtype == "F8_E5M2") return at::kFloat8_e5m2;
  if (dtype == "F8_E8M0") return at::kFloat8_e8m0fnu;
  if (dtype == "I8") return at::kChar;
  if (dtype == "U8") return at::kByte;
  if (dtype == "I16") return at::kShort;
  if (dtype == "I32") return at::kInt;
  if (dtype == "I64") return at::kLong;
  if (dtype == "BOOL") return at::kBool;
  throw std::runtime_error("unsupported DeepSeek weight dtype: " +
                           std::string(dtype));
}

std::uint64_t dtype_bytes(std::string_view dtype) {
  if (dtype == "BOOL" || dtype == "I8" || dtype == "U8" ||
      dtype == "F8_E4M3" || dtype == "F8_E5M2" || dtype == "F8_E8M0")
    return 1;
  if (dtype == "I16" || dtype == "F16" || dtype == "BF16") return 2;
  if (dtype == "I32" || dtype == "F32") return 4;
  if (dtype == "I64" || dtype == "F64") return 8;
  throw std::runtime_error("unsupported DeepSeek weight dtype: " +
                           std::string(dtype));
}

std::optional<std::int64_t> expert_id(std::string_view name) {
  constexpr std::string_view marker = ".ffn.experts.";
  const std::size_t begin = name.find(marker);
  if (begin == std::string_view::npos) return std::nullopt;
  const std::size_t first = begin + marker.size();
  const std::size_t last = name.find('.', first);
  if (last == std::string_view::npos || last == first) return std::nullopt;
  const std::string_view digits = name.substr(first, last - first);
  if (!std::all_of(digits.begin(), digits.end(), [](unsigned char value) {
        return value >= '0' && value <= '9';
      }))
    return std::nullopt;
  return std::stoll(std::string(digits));
}

void apply_serving_packing(DeepseekV4WeightSlice &slice) {
  const bool expert = slice.expert_id.has_value();
  const auto replace = [&](std::string_view before, std::string_view after) {
    const std::size_t position = slice.parameter_name.find(before);
    if (position != std::string::npos)
      slice.parameter_name.replace(position, before.size(), after);
  };
  if (slice.checkpoint_name.ends_with(".w1.weight") ||
      slice.checkpoint_name.ends_with(".w1.scale")) {
    slice.packing = expert ? DeepseekV4PackingKind::ExpertGateUp
                           : DeepseekV4PackingKind::GateUp;
    slice.packed_shard_id = 0;
    replace(".gate_proj.", ".gate_up_proj.");
  } else if (slice.checkpoint_name.ends_with(".w3.weight") ||
             slice.checkpoint_name.ends_with(".w3.scale")) {
    slice.packing = expert ? DeepseekV4PackingKind::ExpertGateUp
                           : DeepseekV4PackingKind::GateUp;
    slice.packed_shard_id = 1;
    replace(".up_proj.", ".gate_up_proj.");
  } else if (expert && (slice.checkpoint_name.ends_with(".w2.weight") ||
                        slice.checkpoint_name.ends_with(".w2.scale"))) {
    slice.packing = DeepseekV4PackingKind::ExpertDown;
  } else if (slice.checkpoint_name.find(".compressor.wkv.weight") !=
             std::string::npos) {
    slice.packing = DeepseekV4PackingKind::CompressorKvGate;
    slice.packed_shard_id = 0;
    replace(".wkv.", ".wkv_gate.");
  } else if (slice.checkpoint_name.find(".compressor.wgate.weight") !=
             std::string::npos) {
    slice.packing = DeepseekV4PackingKind::CompressorKvGate;
    slice.packed_shard_id = 1;
    replace(".wgate.", ".wkv_gate.");
  }
}

} // namespace

std::uint64_t DeepseekV4WeightSlice::local_element_count() const {
  std::uint64_t result = 1;
  for (const std::int64_t extent : local_shape) {
    if (extent < 0 || (extent != 0 && result >
        std::numeric_limits<std::uint64_t>::max() /
            static_cast<std::uint64_t>(extent)))
      throw std::overflow_error("DeepSeek local weight shape overflows");
    result *= static_cast<std::uint64_t>(extent);
  }
  return result;
}

std::uint64_t DeepseekV4WeightSlice::local_size_bytes() const {
  return local_element_count() * dtype_bytes(source.dtype);
}

DeepseekV4WeightLoader::DeepseekV4WeightLoader(
    std::filesystem::path model_directory, DeepseekV4ModelConfig config,
    DeepseekV4WeightSchema schema, std::int64_t tensor_parallel_rank,
    std::int64_t tensor_parallel_size, DeepseekV4AttentionParallel attention)
    : model_directory_(std::move(model_directory)), config_(std::move(config)),
      schema_(std::move(schema)), rank_(tensor_parallel_rank),
      world_size_(tensor_parallel_size), attention_(attention) {
  config_.validate_tensor_parallel(world_size_);
  if (rank_ < 0 || rank_ >= world_size_)
    throw std::invalid_argument("DeepSeek TP rank is outside the world");
  // Attention TP subdivides TP; the attention-TP rank is rank % attn_tp_size.
  if (attention_.dp_attention()
          ? (attention_.attn_tp_size >= world_size_ || world_size_ % attention_.attn_tp_size ||
             attention_.attn_tp_rank != rank_ % attention_.attn_tp_size ||
             config_.num_attention_heads % attention_.attn_tp_size ||
             config_.o_groups % attention_.attn_tp_size)
          : attention_.enable_dp_lm_head)
    throw std::invalid_argument("DeepSeek attention DP partition does not subdivide TP");
}

std::pair<std::int64_t, std::int64_t> DeepseekV4WeightLoader::partition(
    std::string_view name) const {
  if (!attention_.dp_attention()) return {rank_, world_size_};
  const std::pair<std::int64_t, std::int64_t> attention{attention_.attn_tp_rank,
                                                        attention_.attn_tp_size};
  if (name == "embed.weight") return {0, 1};
  if (name == "head.weight") return attention_.enable_dp_lm_head
      ? attention : std::pair<std::int64_t, std::int64_t>{rank_, world_size_};
  // The DSpark stages' DSparkAttention is a DeepseekV4MqaAttention too: its
  // projections follow attention TP as the target's do.
  if (name.find(".attn.wq_b.") != std::string_view::npos ||
      name.find(".attn.wo_a.") != std::string_view::npos ||
      name.find(".attn.wo_b.") != std::string_view::npos)
    return attention;
  return {rank_, world_size_};
}

std::optional<std::int64_t>
DeepseekV4WeightLoader::tensor_parallel_dimension(
    std::string_view name) {
  if (name == "embed.weight" || name == "head.weight") return 0;
  if (name.find(".attn.indexer.") != std::string_view::npos ||
      name.find(".attn.compressor.") != std::string_view::npos)
    return std::nullopt;
  if (name.find(".attn.wq_b.") != std::string_view::npos ||
      name.find(".attn.wo_a.") != std::string_view::npos)
    return 0;
  if (name.find(".attn.wo_b.") != std::string_view::npos) return 1;
  const bool expert_weight = name.find(".ffn.experts.") !=
                                 std::string_view::npos ||
                             name.find(".ffn.shared_experts.") !=
                                 std::string_view::npos;
  if (expert_weight &&
      (name.find(".w1.") != std::string_view::npos ||
       name.find(".w3.") != std::string_view::npos))
    return 0;
  if (expert_weight && name.find(".w2.") != std::string_view::npos) return 1;
  return std::nullopt;
}

DeepseekV4WeightLoadPlan DeepseekV4WeightLoader::plan() const {
  DeepseekV4WeightLoadPlan result;
  std::map<std::string, std::vector<std::string>, std::less<>> by_shard;
  for (const auto &[name, shard] : schema_.weight_map())
    by_shard[shard].push_back(name);
  for (auto& [_, names] : by_shard)
    std::sort(names.begin(), names.end());

  result.weights.reserve(schema_.tensor_count());
  for (const auto &[shard_name, expected_names] : by_shard) {
    SafetensorsFile shard(model_directory_ / shard_name);
    if (shard.tensors().size() != expected_names.size())
      throw std::runtime_error("safetensors shard/index tensor count mismatch: " +
                               shard_name);
    for (const std::string &name : expected_names) {
      DeepseekV4WeightSlice slice;
      slice.checkpoint_name = name;
      slice.shard_file = shard_name;
      slice.source = shard.tensor(name);
      const auto [part_rank, part_size] = partition(name);
      slice.tensor_parallel_rank = part_rank;
      slice.tensor_parallel_size = part_size;
      slice.expert_id = expert_id(name);
      if (name.starts_with("mtp.")) {
        const auto mapped = DeepseekV4WeightSchema::remap_dspark_weight_name(name);
        if (!mapped)
          throw std::runtime_error("unconsumed DeepSeek DSpark weight: " + name);
        slice.component = DeepseekV4WeightComponent::DSpark;
        slice.parameter_name = *mapped;
        ++result.dspark_tensor_count;
      } else {
        slice.component = DeepseekV4WeightComponent::Target;
        slice.parameter_name =
            DeepseekV4WeightSchema::remap_target_weight_name(name);
        ++result.target_tensor_count;
      }
      slice.tensor_parallel_dimension = tensor_parallel_dimension(name);
      slice.local_shape = slice.source.shape;
      if (slice.tensor_parallel_dimension) {
        const std::int64_t dimension = *slice.tensor_parallel_dimension;
        if (dimension < 0 || dimension >=
                static_cast<std::int64_t>(slice.source.shape.size()))
          throw std::runtime_error("invalid TP dimension for " + name);
        const std::int64_t extent = slice.source.shape[dimension];
        if (extent % part_size != 0)
          throw std::runtime_error("DeepSeek weight is not TP divisible: " + name);
        slice.narrow_length = extent / part_size;
        slice.narrow_start = part_rank * slice.narrow_length;
        slice.local_shape[dimension] = slice.narrow_length;
      } else if (!slice.source.shape.empty()) {
        slice.narrow_length = slice.source.shape.front();
      }
      apply_serving_packing(slice);
      result.source_bytes += slice.source.size_bytes();
      result.rank_local_bytes += slice.local_size_bytes();
      result.weights.push_back(std::move(slice));
    }
  }
  if (result.weights.size() != schema_.tensor_count() ||
      result.target_tensor_count == 0 || result.dspark_tensor_count == 0)
    throw std::runtime_error("DeepSeek weight plan did not consume the index");
  return result;
}

void DeepseekV4WeightLoader::visit(const DeepseekV4WeightLoadPlan &plan,
                                   const Visitor &visitor) const {
  std::map<std::string, std::vector<const DeepseekV4WeightSlice *>, std::less<>>
      by_shard;
  for (const auto &slice : plan.weights)
    by_shard[slice.shard_file].push_back(&slice);
  std::size_t visited = 0;
  for (const auto &[shard_name, slices] : by_shard) {
    SafetensorsFile shard(model_directory_ / shard_name);
    for (const DeepseekV4WeightSlice *slice : slices) {
      visitor(*slice, shard.data(slice->checkpoint_name));
      ++visited;
    }
  }
  if (visited != plan.weights.size())
    throw std::runtime_error("DeepSeek streaming loader skipped a weight");
}

at::Tensor DeepseekV4WeightLoader::load(
    const DeepseekV4WeightSlice &slice, const at::Device &device) const {
  SafetensorsFile shard(model_directory_ / slice.shard_file);
  const auto bytes = shard.data(slice.checkpoint_name);
  at::Tensor view = at::from_blob(
      const_cast<std::byte *>(bytes.data()), slice.source.shape,
      at::TensorOptions().device(at::kCPU).dtype(scalar_type(slice.source.dtype)));
  if (slice.tensor_parallel_dimension)
    view = view.narrow(*slice.tensor_parallel_dimension, slice.narrow_start,
                       slice.narrow_length);
  return device.is_cpu() ? view.clone() : view.contiguous().to(device);
}

} // namespace qvac_grid
