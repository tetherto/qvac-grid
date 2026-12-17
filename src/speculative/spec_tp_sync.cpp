#include "qvac_grid/speculative/spec_tp_sync.h"
#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/model_executor/memory_defaults.h"
#include <c10/cuda/CUDACachingAllocator.h>
#include <algorithm>
#include <array>
#include <cctype>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

namespace qvac_grid {
namespace {
using Site = SpecTpSyncSite;
constexpr std::array names{
    std::pair{Site::DSPARK_MEM, "dspark-mem"},
    std::pair{Site::DSPARK_PLAN, "dspark-plan"},
    std::pair{Site::DSPARK_ACCEPT_GREEDY, "dspark-accept-greedy"},
    std::pair{Site::DSPARK_ACCEPT_SAMPLE, "dspark-accept-sample"},
    std::pair{Site::DSPARK_ACCEPT_GRAPH, "dspark-accept-graph"},
    std::pair{Site::DSPARK_TARGET, "dspark-target"},
    std::pair{Site::DSPARK_DRAFT, "dspark-draft"},
    std::pair{Site::DFLASH_MEM, "dflash-mem"},
    std::pair{Site::DFLASH_SELECTOR, "dflash-selector"},
    std::pair{Site::DFLASH_ACCEPT_SAMPLE, "dflash-accept-sample"},
    std::pair{Site::DFLASH_ACCEPT_GREEDY, "dflash-accept-greedy"},
    std::pair{Site::DFLASH_TARGET, "dflash-target"}};
std::set<Site> resolve(const std::string& name) {
  if (name == "all") {
    std::set<Site> out;
    for (const auto& [site, slug] : names) out.insert(site);
    return out;
  }
  if (name == "off" || name == "none") return {};
  if (name == "init") return {Site::DSPARK_MEM, Site::DFLASH_MEM};
  if (name == "rng") return {Site::DSPARK_MEM, Site::DFLASH_MEM,
      Site::DSPARK_ACCEPT_SAMPLE, Site::DSPARK_TARGET, Site::DFLASH_SELECTOR,
      Site::DFLASH_ACCEPT_SAMPLE, Site::DFLASH_TARGET};
  for (const auto* retired : {"dspark-draft-greedy", "dspark-draft-sample",
      "dspark-draft-multinomial", "dspark-graph-sample", "dspark-graph-greedy",
      "2", "3", "4", "5", "6"}) {
    if (name == retired) {
      std::cerr << "SGLANG_SPEC_TP_SYNC token '" << name
                << "' is retired; it selects 'dspark-draft'.\n";
      return {Site::DSPARK_DRAFT};
    }
  }
  for (const auto& [site, slug] : names)
    if (name == slug || name == std::to_string(static_cast<int>(site))) return {site};
  throw std::invalid_argument("SGLANG_SPEC_TP_SYNC: unknown token '" + name + "'.");
}
std::string_view environment_policy() {
  const char* value = std::getenv("SGLANG_SPEC_TP_SYNC");
  return value ? value : "init";
}
}  // namespace

std::set<Site> parse_spec_tp_sync(std::string_view input) {
  std::string policy;
  for (unsigned char c : input) {
    if (c == ' ') continue;
    policy += c == '_' ? '-' : static_cast<char>(std::tolower(c));
  }
  std::set<Site> result;
  for (std::size_t begin = 0; begin <= policy.size();) {
    const auto end = policy.find(',', begin);
    auto token = policy.substr(begin, end == std::string::npos ? end : end - begin);
    if (!token.empty()) {
      const bool negate = token.front() == '-';
      const auto values = resolve(negate ? token.substr(1) : token);
      for (const auto site : values) {
        if (negate) result.erase(site);
        else result.insert(site);
      }
    }
    if (end == std::string::npos) break;
    begin = end + 1;
  }
  return result;
}

SpecTpSync::SpecTpSync(std::shared_ptr<NcclGroup> group)
    : SpecTpSync(std::move(group), environment_policy()) {}
SpecTpSync::SpecTpSync(std::shared_ptr<NcclGroup> group, std::string_view policy)
    : group_(std::move(group)), sites_(parse_spec_tp_sync(policy)) {
  // Parsing deliberately precedes the TP1 no-op: an invalid policy fails even
  // on one rank.
  if (!group_ || group_->world_size() <= 1) sites_.clear();
}
void SpecTpSync::sync(Site site, at::Tensor& values) const {
  if (enabled(site)) group_->broadcast(values, 0);
}
double SpecTpSync::available_memory_gb(Site site, int device,
    const std::shared_ptr<NcclGroup>& group) const {
  c10::cuda::CUDACachingAllocator::emptyCache();
  return reduce_available_memory_gb(site, available_device_memory_bytes(device), group);
}
double SpecTpSync::reduce_available_memory_gb(Site site, std::int64_t bytes,
    const std::shared_ptr<NcclGroup>& group) const {
  if (!enabled(site) || !group || group->world_size() <= 1)
    return static_cast<double>(bytes) / (1LL << 30);
  // Convert bytes to FP32 before MIN, then convert to GiB. Reuse the existing
  // collective owner; no second CPU communicator is introduced.
  std::vector<at::Tensor> values;
  for (int device : group->devices())
    values.push_back(at::full({1}, static_cast<double>(bytes),
        at::TensorOptions().device(at::kCUDA, device).dtype(at::kFloat)));
  group->all_reduce_min(values);
  return static_cast<double>(values.front().item<float>()) / (1LL << 30);
}
}  // namespace qvac_grid
