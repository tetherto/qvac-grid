#pragma once

#include <ATen/core/Tensor.h>
#include <memory>
#include <set>
#include <string>
#include <string_view>

namespace qvac_grid {
class NcclGroup;
// Stable site handles. Shared with future worker migrations; existing workers
// retain their qualified behavior.
enum class SpecTpSyncSite {
  DSPARK_MEM = 1, DSPARK_PLAN = 7, DSPARK_ACCEPT_GREEDY = 8,
  DSPARK_ACCEPT_SAMPLE = 9, DSPARK_ACCEPT_GRAPH = 10, DSPARK_TARGET = 11,
  DFLASH_MEM = 12, DFLASH_SELECTOR = 13, DFLASH_ACCEPT_SAMPLE = 14,
  DFLASH_ACCEPT_GREEDY = 15, DFLASH_TARGET = 16, DSPARK_DRAFT = 17,
};
std::set<SpecTpSyncSite> parse_spec_tp_sync(std::string_view);
class SpecTpSync {
 public:
  explicit SpecTpSync(std::shared_ptr<NcclGroup>);
  SpecTpSync(std::shared_ptr<NcclGroup>, std::string_view policy);
  bool enabled(SpecTpSyncSite site) const { return sites_.contains(site); }
  void sync(SpecTpSyncSite, at::Tensor&) const;
  // The supplied group is the draft scope's group, while the site policy
  // belongs to the target group.
  double available_memory_gb(SpecTpSyncSite, int device,
      const std::shared_ptr<NcclGroup>& group) const;
  double reduce_available_memory_gb(SpecTpSyncSite, std::int64_t available_bytes,
      const std::shared_ptr<NcclGroup>& group) const;
 private:
  std::shared_ptr<NcclGroup> group_;
  std::set<SpecTpSyncSite> sites_;
};
}  // namespace qvac_grid
