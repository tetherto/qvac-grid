#include "qvac_grid/models/deepseek_v41/deepseek_v41_weight_loader.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_moe.h"

#include <cuda_runtime_api.h>
#include <limits>
#include <sys/mman.h>
#include <unistd.h>

namespace qvac_grid {

WeightLoader deepseek_v41_engram_row_loader(std::int64_t total_rows,
                                           std::int64_t row_start,
                                           std::int64_t rows) {
  if (total_rows < 0 || row_start < 0 || rows < 0 || row_start > total_rows - rows)
    throw std::invalid_argument("invalid Engram row range");
  return [=](Parameter& param, const at::Tensor& source, const LoadedShardId&) {
    if (source.dim() != 2 || param.data.dim() != 2 || source.size(0) != total_rows ||
        param.data.size(0) != rows || source.size(1) != param.data.size(1) ||
        source.scalar_type() != param.data.scalar_type())
      throw std::invalid_argument("Engram checkpoint shape/dtype mismatch");
    param.data.copy_(source.narrow(0, row_start, rows));
  };
}

DeepseekV41EngramTable::DeepseekV41EngramTable(
    const DeepseekV41EngramLayout& layout, std::size_t layer,
    std::int64_t total_rows, std::int64_t dim, std::int64_t rank, std::int64_t tp,
    at::Device device, EngramConfig config, NcclGroup* group, bool mxfp4)
    : total_rows_(total_rows) {
  const auto [begin, end] = layout.shard_range(layer, total_rows, rank, tp);
  row_start = begin; rows = end - begin;
  embedding = std::make_unique<EngramEmbedding>(begin,rows,dim,device,std::move(config),group,mxfp4);
  weight=embedding->weight;scale=embedding->scale;
}

void DeepseekV41EngramTable::bind(ModelWeights& parameters, const std::string& prefix) {
  parameters.add(prefix + ".weight", weight, deepseek_v41_engram_row_loader(total_rows_, row_start, rows));
  parameters.add(prefix + ".scale", scale, deepseek_v41_engram_row_loader(total_rows_, row_start, rows));
}

DeepseekV41ExpertWeights::DeepseekV41ExpertWeights(
    std::int64_t experts, std::int64_t hidden, std::int64_t intermediate,
    std::int64_t rank, std::int64_t tp, at::Device device, std::int64_t ep, bool nvfp4) {
  if (tp <= 0 || rank < 0 || rank >= tp || ep <= 0 || tp % ep || experts <= 0 || experts % ep)
    throw std::invalid_argument("DeepSeek MXFP4 experts require --ep-size dividing the TP size "
                                "and n_routed_experts");
  // MoE groups: moe_tp_size = TP / EP consecutive ranks share one expert block,
  // each holding 1 / moe_tp_size of the intermediate dimension; EP == 1 is one
  // block over the whole TP group, EP == TP one block per rank at the full
  // intermediate size.
  experts_ = experts;
  moe_tp_ = tp / ep;
  moe_tp_rank_ = rank % moe_tp_;
  const auto local_experts = experts / ep;
  first_expert_ = (rank / moe_tp_) * local_experts;
  if (hidden <= 0 || hidden % 256 || intermediate <= 0 || intermediate % moe_tp_ ||
      (intermediate / moe_tp_) % 32)
    throw std::invalid_argument("DeepSeek MXFP4 Marlin requires hidden divisible by 256 and MoE-TP-local intermediate divisible by 32");
  const auto local = intermediate / moe_tp_;
  const auto options = at::TensorOptions().device(device);
  if (nvfp4) {
    w13 = at::empty({local_experts, 2 * local, hidden / 2}, options.dtype(at::kByte));
    w2 = at::empty({local_experts, hidden, local / 2}, options.dtype(at::kByte));
    s13 = at::empty({local_experts, 2 * local, hidden / 16}, options.dtype(at::kFloat8_e4m3fn));
    s2 = at::empty({local_experts, hidden, local / 16}, options.dtype(at::kFloat8_e4m3fn));
    g13 = at::empty({local_experts, 2}, options.dtype(at::kFloat));
    g2 = at::empty({local_experts}, options.dtype(at::kFloat));
    input13 = at::empty_like(g13);
    input2 = at::empty_like(g2);
    return;
  }
  w13 = at::empty({local_experts, 2 * local, hidden / 2}, options.dtype(at::kChar));
  w2 = at::empty({local_experts, hidden, local / 2}, options.dtype(at::kChar));
  s13 = at::full({local_experts, 2 * local, hidden / 32}, 127, options.dtype(at::kByte)).view(at::kFloat8_e8m0fnu);
  s2 = at::full({local_experts, hidden, local / 32}, 127, options.dtype(at::kByte)).view(at::kFloat8_e8m0fnu);
}

void DeepseekV41ExpertWeights::bind(
    ModelWeights& parameters, const std::string& prefix,
    std::map<std::string, DeepseekV41ExpertLoader>& loaders) {
  for (auto [suffix, tensor] : std::initializer_list<std::pair<const char*, at::Tensor*>>{
      {"w13_weight", &w13}, {"w2_weight", &w2},
      {g13.defined() ? "w13_weight_scale" : "w13_weight_scale_inv", &s13},
      {g2.defined() ? "w2_weight_scale" : "w2_weight_scale_inv", &s2},
      {"w13_weight_scale_2", &g13}, {"w2_weight_scale_2", &g2},
      {"w13_input_scale", &input13}, {"w2_input_scale", &input2}}) {
    if (!tensor->defined()) continue;
    const auto name = prefix + "." + suffix;
    parameters.add(name, *tensor);
    loaders.emplace(name, [first = first_expert_, experts = experts_, rank = moe_tp_rank_,
                           tp = moe_tp_](Parameter& param, const at::Tensor& source,
                                         const std::string& shard, std::int64_t global_expert) {
      if (global_expert < 0 || global_expert >= experts ||
          (shard != "w1" && shard != "w2" && shard != "w3") ||
          source.scalar_type() != param.data.scalar_type())
        throw std::invalid_argument("invalid DeepSeek MXFP4 expert tensor/shard");
      // FusedMoE.weight_loader: another EP rank's expert is not stored here.
      const auto expert = global_expert - first;
      if (expert < 0 || expert >= param.data.size(0)) return;
      auto target = param.data.select(0, expert);
      if (target.dim() < 2) {
        if (source.numel() != 1)
          throw std::invalid_argument("NVFP4 per-expert scale requires one value");
        if (shard != "w2") target = target.select(0, shard == "w1" ? 0 : 1);
        target.copy_(source.reshape({}));
        return;
      }
      if (source.dim() != 2) throw std::invalid_argument("invalid expert matrix rank");
      const auto dim = shard == "w2" ? 1 : 0;
      const auto width = target.size(dim) / (shard == "w2" ? 1 : 2);
      if (source.size(dim) != width * tp || source.size(1 - dim) != target.size(1 - dim))
        throw std::invalid_argument("DeepSeek MXFP4 expert shape does not match TP partition");
      if (shard != "w2") target = target.narrow(0, shard == "w1" ? 0 : width, width);
      target.copy_(source.narrow(dim, rank * width, width));
    });
  }
}

at::Tensor deepseek_v41_dequant_fp8(const at::Tensor& weight,
                                  const at::Tensor& scale) {
  if (weight.dim() != 2 || scale.dim() != 2 ||
      weight.scalar_type() != at::kFloat8_e4m3fn ||
      (scale.scalar_type() != at::kFloat8_e8m0fnu && scale.scalar_type() != at::kFloat) ||
      scale.size(0) <= 0 || scale.size(1) <= 0 ||
      weight.size(0) % scale.size(0) || weight.size(1) % scale.size(1))
    throw std::invalid_argument("DeepSeek wo_a has incompatible FP8 weight/scales");
  const auto sn = scale.size(0), sk = scale.size(1);
  return (weight.to(at::kFloat).reshape({sn, weight.size(0) / sn, sk, weight.size(1) / sk}) *
          scale.to(at::kFloat).reshape({sn, 1, sk, 1}))
      .reshape(weight.sizes()).to(at::kBFloat16);
}

std::set<std::string> deepseek_v41_load_weights(
    TorchCheckpoint& checkpoint, ModelWeights& parameters,
    std::int64_t num_layers, std::int64_t num_experts, bool fuse_wqa_wkv,
    const std::map<std::string, DeepseekV41ExpertLoader>& expert_loaders,
    const std::function<std::string(std::string_view)>& checkpoint_name_map) {
  std::unordered_set<std::string> names;
  for (const auto& [name, _] : parameters.parameters) names.insert(name);
  std::map<std::string, std::map<std::string, at::Tensor>> pending;
  std::set<std::string> loaded;
  std::set<std::tuple<std::string, std::string, std::int64_t>> pieces;
  for (const auto& checkpoint_name : checkpoint.tensor_names()) {
    const auto mapped_name=checkpoint_name_map ? checkpoint_name_map(checkpoint_name) : checkpoint_name;
    if(mapped_name.empty())continue;
    // wo_a's scale is consumed with its weight, independent of file order.
    if (checkpoint_name.ends_with(".wo_a.scale")) continue;
    const auto route = deepseek_v41_weight_route(
        mapped_name, num_layers, num_experts, fuse_wqa_wkv, names);
    if (route.skip) continue;
    const auto found = parameters.parameters.find(route.parameter);
    if (found == parameters.parameters.end())
      throw std::runtime_error("DeepSeek missing fused parameter: " + route.parameter);
    auto tensor = checkpoint.view(checkpoint_name);
    auto& parameter = *found->second;
    if (checkpoint_name.ends_with(".wo_a.weight") &&
        parameter.data.scalar_type() == at::kBFloat16 &&
        tensor.scalar_type() == at::kFloat8_e4m3fn) {
      const auto scale_name = checkpoint_name.substr(0, checkpoint_name.size() - 6) + "scale";
      tensor = deepseek_v41_dequant_fp8(tensor, checkpoint.view(scale_name));
    }
    if (!pieces.emplace(route.parameter, route.shard + route.pair_part, route.expert).second)
      throw std::runtime_error("duplicate DeepSeek parameter slice: " + checkpoint_name);
    if (!route.pair_part.empty()) {
      auto& pair = pending[route.parameter];
      pair.emplace(route.pair_part, tensor);
      if (pair.size() != 2) continue;
      tensor = pair.contains("q") ? at::cat({pair.at("q"), pair.at("kv")}, 0)
                                   : at::cat({pair.at("kv"), pair.at("gate")}, 0);
      pending.erase(route.parameter);
    }
    LoadedShardId shard;
    if (route.expert >= 0) {
      const auto loader = expert_loaders.find(route.parameter);
      if (loader == expert_loaders.end())
        throw std::runtime_error("missing DeepSeek expert loader: " + route.parameter);
      loader->second(parameter, tensor, route.shard, route.expert);
    } else {
      if (!route.shard.empty()) shard = std::stoll(route.shard);
      if (!parameter.weight_loader)
        throw std::runtime_error("missing DeepSeek weight loader: " + route.parameter);
      parameter.weight_loader(parameter, tensor, shard);
    }
    loaded.insert(route.parameter);
    parameters.note_loaded(route.parameter, shard);
  }
  if (!pending.empty())
    throw std::runtime_error("incomplete DeepSeek projection pair: " + pending.begin()->first);
  // Validate every materialized expert/shard, not just the packed parameter's
  // name. A missing expert must never serve zero-initialized weights.
  for (const auto& [name, _] : expert_loaders)
    for (std::int64_t expert = 0; expert < num_experts; ++expert)
      for (const auto* shard : {"w1", "w2", "w3"}) {
        if ((name.find(".w2_") != std::string::npos) != (std::string_view(shard) == "w2")) continue;
        if (!pieces.contains({name, shard, expert}))
          throw std::runtime_error("incomplete DeepSeek expert parameter: " + name);
      }
  parameters.finish(loaded);
  return loaded;
}

}  // namespace qvac_grid
