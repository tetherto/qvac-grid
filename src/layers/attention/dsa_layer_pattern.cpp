#include "qvac_grid/layers/attention/dsa_layer_pattern.h"

#include <algorithm>
#include <stdexcept>

namespace qvac_grid {
namespace {
const json::Value* present(const json::Value::Object& c, const char* name) {
  const auto i = c.find(name);
  return i == c.end() || i->second.is_null() ? nullptr : &i->second;
}
}  // namespace

bool dsa_layer_skips_topk(const json::Value::Object& c, std::int64_t layer) {
  if (const auto* types = present(c, "indexer_types"))
    return layer >= 0 && static_cast<std::size_t>(layer) < types->array().size() &&
           types->array()[layer].string() == "shared";
  const auto* cli = present(c, "cli_factor");
  const auto factor = cli ? cli->integer() : 1;
  if (factor <= 0) throw std::invalid_argument("cli_factor must be positive");
  if (factor > 1) return layer % factor != 0;
  if (const auto* pattern = present(c, "index_topk_pattern")) {
    if (pattern->is_string())
      return static_cast<std::size_t>(layer) < pattern->string().size() && pattern->string()[layer] == 'S';
    return static_cast<std::size_t>(layer) < pattern->array().size() && pattern->array()[layer].string() == "S";
  }
  const auto* freq_value = present(c, "index_topk_freq");
  const auto freq = freq_value ? freq_value->integer() : 1;
  if (freq <= 0) throw std::invalid_argument("index_topk_freq must be positive");
  if (const auto* offset = present(c, "index_skip_topk_offset")) {
    if (offset->integer() <= 0) throw std::invalid_argument("index_skip_topk_offset must be positive");
    return std::max<std::int64_t>(layer - offset->integer() + 1, 0) % freq != 0;
  }
  return std::max<std::int64_t>(layer - 1, 0) % freq != 0;
}

std::vector<bool> dsa_skip_topk_layers(const json::Value::Object& c,
    const std::vector<std::int64_t>& ids, bool is_draft) {
  std::vector<bool> skips;
  skips.reserve(ids.size());
  for (const auto id : ids) skips.push_back(!is_draft && dsa_layer_skips_topk(c, id));
  return skips;
}
}  // namespace qvac_grid
