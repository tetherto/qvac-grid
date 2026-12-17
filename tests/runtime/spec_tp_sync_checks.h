#pragma once
#include "qvac_grid/speculative/spec_tp_sync.h"

inline void spec_tp_sync_checks(const std::shared_ptr<qvac_grid::NcclGroup>& group) {
  using namespace qvac_grid;
  const auto rank = group->rank();
  auto options = at::TensorOptions().device(at::Device(at::kCUDA, group->devices().front()));
  std::int64_t checks = 0;
  for (const auto* policy : {"init", "all", "rng", "all,-rng", "none", "13,15,16,-15"}) {
    SpecTpSync sync(group, policy);
    const auto enabled = parse_spec_tp_sync(policy);
    for (int id = 1; id <= 17; ++id) {
      const auto site = static_cast<SpecTpSyncSite>(id);
      for (const auto dtype : {at::kInt, at::kLong, at::kFloat}) {
        auto values = at::full({2, 3}, rank + 10, options.dtype(dtype));
        sync.sync(site, values);
        TORCH_CHECK(values.eq(enabled.contains(site) ? 10 : rank + 10).all().item<bool>(),
            "speculative TP decision differs for policy ", policy, " site ", id);
        ++checks;
      }
    }
  }
  // Values are rounded to FP32 before distributed MIN, but keep integer
  // precision when disabled/TP1. Values straddle the one-GiB graph admission
  // threshold.
  for (const auto* policy : {"init", "none", "all,-dflash-mem"}) {
    SpecTpSync sync(group, policy);
    for (const std::int64_t base : {(1LL << 30) - 1, (1LL << 30) + 1,
                                   (81LL << 30) + 123}) {
      const auto local = base + rank * 257;
      const double expected = sync.enabled(SpecTpSyncSite::DFLASH_MEM)
          ? static_cast<double>(static_cast<float>(base)) / (1LL << 30)
          : static_cast<double>(local) / (1LL << 30);
      TORCH_CHECK(sync.reduce_available_memory_gb(SpecTpSyncSite::DFLASH_MEM,
          local, group) == expected, "memory MIN/FP32 ordering differs from T");
      TORCH_CHECK(sync.reduce_available_memory_gb(SpecTpSyncSite::DFLASH_MEM,
          local, nullptr) == static_cast<double>(local) / (1LL << 30),
          "draft identity group must not reduce or round");
      ++checks;
    }
    TORCH_CHECK(sync.available_memory_gb(SpecTpSyncSite::DFLASH_MEM,
        group->devices().front(), group) > 0, "live memory probe failed");
  }
  // Proposal candidate values and IDs gather along the last dimension,
  // preserving rank order before the model applies the final top-k.
  for (const auto dtype : {at::kFloat, at::kLong}) {
    auto values = (at::arange(12, options.dtype(dtype)) + rank * 100).view({2, 2, 3});
    auto gathered = group->all_gather(values);
    for (std::int64_t peer = 0; peer < group->world_size(); ++peer) {
      auto expected = (at::arange(12, options.dtype(dtype)) + peer * 100).view({2, 2, 3});
      TORCH_CHECK(at::equal(gathered.narrow(-1, peer * 3, 3), expected), "candidate gather layout differs");
      ++checks;
    }
  }
  std::cout << "speculative TP sync/gather " << checks << " checks, rank " << rank << '\n';
}
