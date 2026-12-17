#include "qvac_grid/layers/engram_config.h"
#include <stdexcept>
#include <string>

namespace qvac_grid {
EngramConfig EngramConfig::from_json(const json::Value& value) {
  EngramConfig result;
  if (!value.is_null()) for (const auto& [key, v] : value.object()) {
    if (!v.is_string()) throw std::invalid_argument("--engram-config values must be strings");
    if (key == "placement") result.placement = v.string();
    else if (key == "replication") result.replication = v.string();
    else if (key == "lookup") result.lookup = v.string();
    else throw std::invalid_argument("--engram-config: unknown field " + key);
  }
  if (result.lookup == "collective") result.lookup = "auto";
  if ((result.placement != "cpu" && result.placement != "gpu") ||
      (result.replication != "none" && result.replication != "per_node") ||
      (result.lookup != "auto" && result.lookup != "all_reduce" && result.lookup != "peer_read" &&
       result.lookup != "all_to_all" && result.lookup != "reduce_scatter") ||
      (result.lookup == "peer_read" && result.placement != "gpu") ||
      (result.replication == "per_node" && result.placement != "cpu"))
    throw std::invalid_argument("--engram-config: invalid placement/replication/lookup combination");
  // per_node needs shared host-table staging, which is not implemented. Never
  // silently substitute.
  if (result.replication != "none")
    throw std::invalid_argument("--engram-config: per_node is not implemented");
  return result;
}
json::Value EngramConfig::to_json() const {
  return json::Value(json::Value::Object{{"placement",json::Value(placement)},
      {"replication",json::Value(replication)},{"lookup",json::Value(lookup)}});
}
EngramConfig EngramConfig::resolve(std::int64_t tp, bool nvlink, std::int64_t attn_dp,
                                   std::int64_t columns) const {
  if (tp <= 0 || attn_dp <= 0 || tp % attn_dp || columns < 0)
    throw std::invalid_argument("Engram TP/attention-DP sizes must be positive and divide");
  auto result = *this;
  // The exchange lookups need DP attention, and all_to_all whole hash columns
  // per TP rank.
  if ((lookup == "reduce_scatter" || lookup == "all_to_all") && attn_dp <= 1)
    throw std::invalid_argument("--engram-config: lookup '" + lookup +
                                "' applies to DP attention on CUDA.");
  if (lookup == "all_to_all" && (columns <= 0 || columns % tp))
    throw std::invalid_argument("--engram-config: lookup 'all_to_all' needs the " +
                                std::to_string(columns) + " hash columns to divide over --tp-size " +
                                std::to_string(tp) + ".");
  if (result.lookup != "auto") return result;
  if (placement == "gpu" && tp > 1 && nvlink) result.lookup = "peer_read";
  else if (tp > 1 && attn_dp == tp && columns > 0 && columns % tp == 0) result.lookup = "all_to_all";
  else result.lookup = "all_reduce";
  return result;
}
} // namespace qvac_grid
