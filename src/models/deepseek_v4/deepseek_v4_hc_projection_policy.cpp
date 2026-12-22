#include "qvac_grid/models/deepseek_v4/deepseek_v4_hc_projection_policy.h"
#include "qvac_grid/utils/json.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace qvac_grid {
const DeepseekHcProjectionPolicy::Range* DeepseekHcProjectionPolicy::select(std::int64_t rows) const {
  for(const auto& range:ranges)
    if(rows>=range.min_rows && (range.max_rows<0 || rows<=range.max_rows))return &range;
  return nullptr;
}
bool DeepseekHcProjectionPolicy::uses(Backend backend) const {
  return std::any_of(ranges.begin(),ranges.end(),[&](const Range& r){return r.backend==backend;});
}
DeepseekHcProjectionPolicy DeepseekHcProjectionPolicy::hopper() {
  // BLOCK_M 64 for 32..4095 rows, 128 above.
  return {{{Backend::bf16x3,32,4095,64},{Backend::bf16x3,4096,65536,128}},false};
}
DeepseekHcProjectionPolicy deepseek_parse_hc_projection_policy(
    std::string_view payload,std::string_view upstream) {
  const auto p=json::parse(payload);
  if(p.at("format_version").integer()!=1 || p.at("upstream_commit").string()!=upstream)
    throw std::invalid_argument("unsupported HC projection package policy");
  DeepseekHcProjectionPolicy policy;
  policy.plain_fused_sinkhorn=p.at("plain_fused_sinkhorn").boolean();
  if(p.object().contains("fused_combine_all_rows"))
    policy.fused_combine_all_rows=p.at("fused_combine_all_rows").boolean();
  std::int64_t previous_max=31;
  for(const auto& item:p.at("ranges").array()) {
    DeepseekHcProjectionPolicy::Range range;
    const auto& backend=item.at("backend").string();
    if(backend=="hc_mix_stats_bf16x3")range.backend=DeepseekHcProjectionPolicy::Backend::bf16x3;
    else if(backend=="deepgemm_tf32_hc_prenorm")range.backend=DeepseekHcProjectionPolicy::Backend::deepgemm_tf32;
    else throw std::invalid_argument("unknown HC projection backend "+backend);
    range.min_rows=item.at("min_rows").integer();
    range.max_rows=item.object().contains("max_rows") ? item.at("max_rows").integer() : -1;
    if(range.backend==DeepseekHcProjectionPolicy::Backend::bf16x3) {
      range.block_m=item.at("block_m").integer();
      if(item.object().contains("slices"))range.slices=item.at("slices").integer();
    }
    // Ranges start at 32 rows, do not overlap and place any unbounded range last.
    if(previous_max<0 || range.min_rows<=previous_max || range.min_rows<32 ||
       (range.max_rows>=0 && range.max_rows<range.min_rows) ||
       (range.backend==DeepseekHcProjectionPolicy::Backend::bf16x3 && range.block_m!=64 && range.block_m!=128) ||
       (range.slices!=16 && range.slices!=64))
      throw std::invalid_argument("invalid HC projection package policy ranges");
    previous_max=range.max_rows;
    policy.ranges.push_back(range);
  }
  return policy;
}
}  // namespace qvac_grid
