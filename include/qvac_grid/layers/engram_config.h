#pragma once
#include "qvac_grid/utils/json.h"
#include <string>

namespace qvac_grid {
// arg_groups.engram_config: placement defaults independently of the model.
struct EngramConfig {
  std::string placement = "gpu", replication = "none", lookup = "auto";
  static EngramConfig from_json(const json::Value& value);
  json::Value to_json() const;
  // Resolves `auto` (peer_read in one NVLink domain with GPU placement,
  // all_to_all under attention DP over the whole TP group with whole hash
  // columns per rank, else all_reduce) and checks the exchange lookups.
  EngramConfig resolve(std::int64_t tp_size, bool one_nvlink_domain,
                       std::int64_t attn_dp_size = 1, std::int64_t columns = 0) const;
};
} // namespace qvac_grid
