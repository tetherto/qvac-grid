#pragma once

#include "qvac_grid/kernels/autotune_table.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace qvac_grid {

// Replay the package's recorded MoERunner profiles, as the other FlashInfer
// GEMMs replay package tuning data. Preserve its complete cache signature:
// equal GEMM dimensions alone do not imply compatible routing/placement.
class FlashinferMoeTactics {
 public:
  using Shapes = std::vector<std::vector<std::int64_t>>;
  FlashinferMoeTactics(const json::Value& data, const Shapes& shapes,
                      const std::vector<std::string>& extras) {
    for (const auto& value : data.object().at("flashinfer_moe").array()) {
      const auto& row = value.object();
      Shapes recorded;
      for (const auto& shape : row.at("shapes").array()) {
        std::vector<std::int64_t> dims;
        for (const auto& dim : shape.array()) dims.push_back(dim.integer());
        recorded.push_back(std::move(dims));
      }
      std::vector<std::string> options;
      for (const auto& option : row.at("extras").array())
        options.push_back(option.string());
      if (recorded != shapes || options != extras) continue;
      if (row.at("runner").string() != "MoERunner")
        throw std::runtime_error("FlashInfer MoE tuning: unsupported runner");
      const auto op = row.at("op").string();
      const auto stage = op == "trtllm::fused_moe::gemm1" ? 0 :
                         op == "trtllm::fused_moe::gemm2" ? 1 : -1;
      if (stage < 0) throw std::runtime_error("FlashInfer MoE tuning: unknown stage");
      const auto bucket = row.at("m_bucket").integer();
      const auto tactic = row.at("tactic").integer();
      if (bucket <= 0 || tactic < 0)
        throw std::runtime_error("FlashInfer MoE tuning: invalid bucket/tactic");
      auto it = tactics_.try_emplace(bucket, std::array<std::int64_t, 2>{-1, -1}).first;
      if (it->second[stage] != -1)
        throw std::runtime_error("FlashInfer MoE tuning: duplicate stage/bucket");
      it->second[stage] = tactic;
    }
    for (const auto& [bucket, stages] : tactics_)
      if (stages[0] < 0 || stages[1] < 0)
        throw std::runtime_error("FlashInfer MoE tuning: incomplete GEMM stage pair");
  }

  [[nodiscard]] std::array<std::int64_t, 2> operator()(std::int64_t rows) const {
    // Outside tuning mode a cache miss selects tactic -1.
    if (tactics_.empty()) return {-1, -1};
    // FlashInfer's make_hybrid_bucket_mapper clamps to the tuned ceiling.
    const auto bucket = std::min(AutotuneTable::hybrid_bucket(rows), tactics_.rbegin()->first);
    const auto found = tactics_.find(bucket);
    return found == tactics_.end() ? std::array<std::int64_t, 2>{-1, -1} : found->second;
  }

 private:
  std::map<std::int64_t, std::array<std::int64_t, 2>> tactics_;
};
}  // namespace qvac_grid
