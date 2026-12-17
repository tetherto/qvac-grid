#include "qvac_grid/models/deepseek_v41/deepseek_v41_weight_mapping.h"

#include <charconv>
#include <limits>
#include <stdexcept>

namespace qvac_grid {
namespace {
void replace(std::string& name, std::string_view from, std::string_view to) {
  std::size_t pos = 0;
  while ((pos = name.find(from, pos)) != std::string::npos) {
    name.replace(pos, from.size(), to);
    pos += to.size();
  }
}
// Trial division is exact for the int64 table sizes and fast for the small
// number of primes in the metadata. No probabilistic hash-layout decisions.
bool prime(std::int64_t n) {
  if (n < 2) return false;
  if (n % 2 == 0) return n == 2;
  for (std::int64_t d = 3; d <= n / d; d += 2)
    if (n % d == 0) return false;
  return true;
}
}

std::string deepseek_v41_remap_weight_name(std::string name) {
  if (name.starts_with("vision.")) {
    replace(name, ".attn.wqkv.", ".attn.qkv_proj.");
    replace(name, ".attn.wo.", ".attn.proj.");
    return name;
  }
  if (name.starts_with("aligner.") || name.starts_with("image_")) return name;
  if (name.starts_with("embed.")) return "model.embed_tokens." + name.substr(6);
  if (name.starts_with("head.")) return "lm_head." + name.substr(5);
  if (name == "norm.weight") return "model.norm.weight";
  if (name.starts_with("hc_head_")) return "model." + name;
  if (name.starts_with("layers.")) name = "model." + name;
  for (const auto& [from, to] : {
      std::pair{".attn.", ".self_attn."}, {".ffn.", ".mlp."},
      {".attn_norm.", ".input_layernorm."},
      {".ffn_norm.", ".post_attention_layernorm."}}) replace(name, from, to);
  if ((name.find("self_attn") != std::string::npos ||
       name.find(".engram.wkv.") != std::string::npos) && name.ends_with(".scale"))
    name = name.substr(0, name.size() - 6) + ".weight_scale_inv";
  for (const auto& [from, to] : {
      std::pair{".gate.tid2eid", ".topk.tid2eid"},
      {".gate.bias", ".gate.e_score_correction_bias"},
      {".w1.", ".gate_proj."}, {".w2.", ".down_proj."},
      {".w3.", ".up_proj."}}) replace(name, from, to);
  if (name.find("mlp") != std::string::npos && name.ends_with(".scale"))
    name = name.substr(0, name.size() - 6) + ".weight_scale_inv";
  return name;
}

DeepseekV41WeightRoute deepseek_v41_weight_route(
    std::string_view checkpoint_name, std::int64_t layers,
    std::int64_t experts, bool fuse, const std::unordered_set<std::string>& params) {
  auto name = deepseek_v41_remap_weight_name(std::string(checkpoint_name));
  const auto skipped = [&] { return DeepseekV41WeightRoute{.parameter = name, .skip = true}; };
  if (name.starts_with("vision.") || name.starts_with("aligner.") || name.starts_with("image_") ||
      name.ends_with(".gate.e_score_correction_bias_vl"))
    return params.contains(name) ? DeepseekV41WeightRoute{.parameter=name} : skipped();
  if (name.starts_with("vision.") || name.starts_with("aligner.") ||
      name.starts_with("image_") || name.ends_with(".gate.e_score_correction_bias_vl") ||
      name.starts_with("mtp") || name.find("rotary_emb.inv_freq") != std::string::npos)
    return skipped();
  if (name.starts_with("model.layers.")) {
    const auto end = name.find('.', 13);
    if (end == std::string::npos)
      throw std::invalid_argument("invalid DeepSeek layer weight name: " + name);
    std::int64_t layer = -1;
    const auto [p, ec] = std::from_chars(name.data() + 13, name.data() + end, layer);
    if (end == std::string::npos || ec != std::errc{} || p != name.data() + end || layer < 0)
      throw std::invalid_argument("invalid DeepSeek layer weight name: " + name);
    if (layer >= layers) return skipped();
  }
  for (const auto& [part, shard] : {std::pair{"gate_proj", "0"}, {"up_proj", "1"}}) {
    if (name.find(part) == std::string::npos) continue;
    if (name.find("mlp.experts.") != std::string::npos && !params.contains(name)) continue;
    auto mapped = name;
    replace(mapped, part, "gate_up_proj");
    if (mapped.ends_with(".bias") && !params.contains(mapped)) continue;
    if (!params.contains(mapped)) throw std::invalid_argument("missing stacked parameter: " + mapped);
    return {.parameter = mapped, .shard = shard};
  }
  bool unmatched_expert = false;
  for (std::int64_t expert = 0; expert < experts; ++expert) {
    for (const auto& [part, shard] : {std::pair{"gate_proj", "w1"},
                                    {"down_proj", "w2"}, {"up_proj", "w3"}}) {
      const auto key = "experts." + std::to_string(expert) + "." + part + ".";
      if (name.find(key) == std::string::npos) continue;
      auto mapped = name;
      replace(mapped, key, std::string(shard) == "w2" ? "experts.w2_" : "experts.w13_");
      if (!params.contains(mapped)) { unmatched_expert = true; continue; }
      return {.parameter = mapped, .shard = shard, .expert = expert};
    }
  }
  if (unmatched_expert || (name.ends_with(".bias") && !params.contains(name))) return skipped();
  const auto last = name.rfind('.');
  const auto prev = last == std::string::npos ? last : name.rfind('.', last - 1);
  if (prev != std::string::npos) {
    const auto base = name.substr(0, prev);
    const auto fused = base + ".wkv_gate.weight";
    if (name.find(".compressor.w") != std::string::npos &&
        name.find(".wkv_gate.") == std::string::npos && params.contains(fused)) {
      if (!name.ends_with(".wkv.weight") && !name.ends_with(".wgate.weight"))
        throw std::invalid_argument("invalid fused compressor weight: " + name);
      return {.parameter = fused, .pair_part = name.ends_with(".wkv.weight") ? "kv" : "gate"};
    }
  }
  if (fuse && name.find(".compressor.") == std::string::npos &&
      name.find(".engram.") == std::string::npos) {
    for (const auto* suffix : {"weight", "weight_scale_inv", "qweight", "qweight_type"}) {
      for (const auto* part : {"wq_a", "wkv"}) {
        if (!name.ends_with(std::string(".") + part + "." + suffix)) continue;
        replace(name, std::string(".") + part + ".", ".wqkv_a.");
        return {.parameter = name, .pair_part = std::string(part) == "wq_a" ? "q" : "kv"};
      }
    }
  }
  if (!params.contains(name) && (name.find("k_scale") != std::string::npos ||
                                name.find("v_scale") != std::string::npos)) {
    replace(name, name.find("k_scale") != std::string::npos ? "k_proj" : "v_proj", "attn_mqa");
  }
  return {.parameter = name, .skip = !params.contains(name)};
}

DeepseekV41EngramLayout DeepseekV41EngramLayout::build(
    std::int64_t layers, std::int64_t ngram, std::int64_t heads, std::int64_t vocab) {
  if (layers < 0 || ngram < 1 || heads < 0 || vocab < 1)
    throw std::invalid_argument("invalid Engram layout dimensions");
  DeepseekV41EngramLayout result;
  std::int64_t current = vocab - 1;
  for (std::int64_t layer = 0; layer < layers; ++layer) {
    std::vector<std::int64_t> bounds{0};
    for (std::int64_t n = 1; n < ngram; ++n)
      for (std::int64_t h = 0; h < heads; ++h) {
        do {
          if (current == std::numeric_limits<std::int64_t>::max())
            throw std::overflow_error("Engram prime exceeds int64");
          ++current;
        } while (!prime(current));
        if (bounds.back() > std::numeric_limits<std::int64_t>::max() - current)
          throw std::overflow_error("Engram table exceeds int64");
        bounds.push_back(bounds.back() + current);
      }
    result.column_bounds.push_back(std::move(bounds));
  }
  return result;
}
std::pair<std::int64_t, std::int64_t> DeepseekV41EngramLayout::shard_range(
    std::size_t layer, std::int64_t rows, std::int64_t rank, std::int64_t tp) const {
  const auto& b = column_bounds.at(layer);
  if (tp <= 0 || rank < 0 || rank >= tp || rows != b.back())
    throw std::invalid_argument("Engram shard dimensions or table size mismatch");
  const auto cols = static_cast<std::int64_t>(b.size() - 1);
  if (cols % tp == 0) return {b[rank * (cols / tp)], b[(rank + 1) * (cols / tp)]};
  // Quotient/remainder avoids overflowing rows * rank.
  return {rows / tp * rank + (rows % tp) * rank / tp,
          rows / tp * (rank + 1) + (rows % tp) * (rank + 1) / tp};
}
}  // namespace qvac_grid
