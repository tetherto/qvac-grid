#pragma once
#include "qvac_grid/model_loader/gdn_weight_loader.h"
#include "qvac_grid/model_loader/packed_weight_loader.h"
#include "qvac_grid/models/qwen3_5/qwen3_5_weight_loader.h"

namespace qvac_grid {
using QwenWeightRegistries = std::map<int, ModelWeights>;
inline ModelWeights *qwen_weight_registry(QwenWeightRegistries *registries,
                                          int device) {
  return registries ? &registries->at(device) : nullptr;
}
inline at::ScalarType qwen_weight_dtype(const std::string &dtype) {
  if (dtype == "BF16")
    return at::kBFloat16;
  if (dtype == "F16")
    return at::kHalf;
  if (dtype == "F32")
    return at::kFloat;
  if (dtype == "F8_E4M3")
    return at::kFloat8_e4m3fn;
  if (dtype == "F8_E5M2")
    return at::kFloat8_e5m2;
  if (dtype == "F8_E8M0")
    return at::kFloat8_e8m0fnu;
  if (dtype == "I64")
    return at::kLong;
  if (dtype == "I32")
    return at::kInt;
  if (dtype == "U8")
    return at::kByte;
  throw std::invalid_argument("unsupported Qwen parameter dtype: " + dtype);
}
inline void qwen_check_unquantized_source(const std::string &name,
                                          const std::string &dtype) {
  if (dtype != "BF16" && dtype != "F16" && dtype != "F32")
    throw std::invalid_argument(
        "Qwen4Exp projection " + name + " has " + dtype +
        " checkpoint storage; a quantized weight loader is required");
}
inline void
qwen_require_unquantized_weights(TorchCheckpoint &checkpoint,
                                 const std::vector<std::string> &names) {
  for (const auto &name : names)
    qwen_check_unquantized_source(name, checkpoint.tensor_info(name).dtype);
}
// Storage construction reads only safetensors metadata. The model iterator
// supplies values later; standalone component callers can still load eagerly.
inline at::Tensor qwen_weight_parameter(TorchCheckpoint &checkpoint,
                                        const std::string &name,
                                        const at::Device &device,
                                        ModelWeights *registry) {
  if (!registry)
    return checkpoint.load(name, device);
  auto info = checkpoint.tensor_info(name);
  auto value = at::empty(info.shape, at::TensorOptions().device(device).dtype(
                                         qwen_weight_dtype(info.dtype)));
  registry->add(name, value);
  return value;
}
inline at::Tensor
qwen_weight_shard(TorchCheckpoint &checkpoint, const std::string &name,
                  const at::Device &device, ModelWeights *registry,
                  std::int64_t dim, std::int64_t rank, std::int64_t world,
                  std::optional<at::ScalarType> dtype = std::nullopt) {
  auto info = checkpoint.tensor_info(name);
  if (world <= 0 || rank < 0 || rank >= world || info.shape.at(dim) % world)
    throw std::invalid_argument("invalid Qwen parameter partition: " + name);
  const auto local = info.shape.at(dim) / world;
  if (!registry) {
    auto value = checkpoint.load_narrow(name, dim, rank * local, local, device);
    return dtype ? value.to(*dtype) : value;
  }
  info.shape.at(dim) = local;
  auto value =
      at::empty(info.shape, at::TensorOptions().device(device).dtype(
                                dtype.value_or(qwen_weight_dtype(info.dtype))));
  registry->add(name, value,
                [dim, rank, local](Parameter &param, const at::Tensor &source,
                                   const LoadedShardId &) {
                  param.data.copy_(source.narrow(dim, rank * local, local));
                });
  return value;
}
inline at::Tensor qwen_register_linear(ModelWeights &registry,
                                       const std::shared_ptr<LinearBase> &layer,
                                       const std::string &prefix) {
  registry.add(*layer, prefix);
  // Keep bound parameter-loader references alive through model loading.
  registry.after_loading.push_back([layer] {});
  return layer->param("weight").data;
}
// The same parameter loaders serve model-level loading and component fixtures.
template <class Layer>
inline std::shared_ptr<Layer> qwen_load_linear(
    TorchCheckpoint &checkpoint, std::shared_ptr<Layer> layer,
    ModelWeights *registry, std::vector<StackedParam> mapping = {}) {
  if (mapping.empty()) mapping.push_back({layer->prefix(), {}});
  for (const auto &source : mapping)
    qwen_require_unquantized_weights(checkpoint, {source.checkpoint_module + ".weight"});
  if (registry)
    qwen_register_linear(*registry, layer, layer->prefix());
  else
    load_weights(*layer, checkpoint, mapping);
  return layer;
}
inline void qwen_register_ple_shards(ModelWeights &registry,
                                     TorchCheckpoint &checkpoint,
                                     const std::vector<std::string> &names,
                                     const at::Tensor &table,
                                     std::int64_t vocabulary_start,
                                     std::int64_t vocabulary_end) {
  std::int64_t shard_start = 0;
  for (const auto &name : names) {
    const auto rows = checkpoint.tensor_info(name).shape.at(0);
    const auto begin = std::max(shard_start, vocabulary_start);
    const auto end = std::min(shard_start + rows, vocabulary_end);
    if (begin < end) {
      auto target = table.narrow(0, begin - vocabulary_start, end - begin);
      registry.add(name, target,
                   [offset = begin - shard_start, count = end - begin](
                       Parameter &param, const at::Tensor &source,
                       const LoadedShardId &) {
                     param.data.copy_(source.narrow(0, offset, count));
                   });
    }
    shard_start += rows;
  }
}
inline void initialize_qwen_weight_registries(QwenWeightRegistries &registries,
                                              const std::vector<int> &devices,
                                              bool mtp = false) {
  for (int device : devices)
    registries[device].name_mapper = [mtp](std::string name) {
      return qwen3_5_parameter_name(std::move(name), mtp);
    };
}
// Qwen4Exp uses the same QKV/gate-up/GDN stacked mapping as Qwen3.5. Expert
// mappings are registered by each FusedMoE layer.
template <class Weights>
inline auto qwen4_exp_load_weights(ModelWeights &registry, Weights &&sources,
                                   bool mtp = false) {
  return qwen3_5_load_weights(
      registry,
      [&](auto &&visit) {
        sources([&](const std::string &name, auto &&get_tensor) {
          // PLE hash metadata is a buffer used to construct the pinned-table
          // range.
          if (name.ends_with(".ple_embedding.layer_multipliers") ||
              name.ends_with(".ple_embedding.ngram_heads_vocab_sizes") ||
              name.ends_with(".ple_embedding.ngram_heads_offsets"))
            return;
          if (name.find(".ngram_embedding.shard_") != std::string::npos &&
              !registry.parameters.contains(registry.name_mapper(name)))
            return;
          visit(name, get_tensor);
        });
      },
      mtp);
}
inline void qwen4_exp_load_weights(QwenWeightRegistries &registries,
                                   TorchCheckpoint &checkpoint,
                                   bool mtp = false) {
  for (auto &[device, registry] : registries)
    qwen4_exp_load_weights(
        registry,
        [&](auto &&visit) {
          for (const auto &name : checkpoint.tensor_names())
            visit(name, [&] { return checkpoint.view(name); });
        },
        mtp);
}
} // namespace qvac_grid
